// Copyright (C) 2024-2026 Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
//! Exact reference for a narrow adaptive-observation SPC subject.
//!
//! The subject is a Bernoulli attribute monitor with a positive-count alarm
//! threshold. Inspection is selected before the current wafer outcome is
//! revealed, with probability conditioned only on prior admitted positives.
//! A finite-state dynamic program computes alarm probability and workload in
//! physical-wafer time. It does not infer a real fab's sampling mechanism,
//! cover current-proxy/MNAR selection, or implement a production control chart.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

pub const AOSPC_INPUT_SCHEMA_V1: &str =
    "luminous.semi-bench.aospc-bernoulli-input.v1";
pub const AOSPC_REPORT_SCHEMA_V1: &str =
    "luminous.semi-bench.aospc-bernoulli-report.v1";

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AospcSelectionClassV1 {
    /// Selection depends only on the prior admitted monitoring filtration.
    PredictablePastOnly,
    /// Selection uses a current-wafer proxy without a qualified conditional model.
    CurrentProxyUnmodeled,
    /// Selection is outcome-dependent or otherwise MNAR/unmodeled.
    OutcomeDependentOrUnknown,
    /// Selection-policy/event inventory or its ordering is incomplete.
    InventoryIncomplete,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AospcEvaluationStatusV1 {
    Evaluated,
    Unidentifiable,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AospcBernoulliInputV1 {
    pub schema: String,
    pub episode_id: String,
    pub selection_policy_id: String,
    pub selection_policy_revision: u64,
    pub selection_class: AospcSelectionClassV1,
    /// Number of physical wafers in the finite exposure horizon.
    pub horizon_wafers: u64,
    /// Alarm occurs after this many admitted positive observations.
    pub alarm_positive_count_threshold: u64,
    /// In-control probability of a positive physical outcome per wafer.
    pub in_control_positive_probability: f64,
    /// Optional post-change probability, applied at change_point_wafer.
    pub out_of_control_positive_probability: Option<f64>,
    /// One-based physical wafer index at which the alternative starts.
    pub change_point_wafer: Option<u64>,
    /// pi[k] is the probability of inspecting the next wafer after k
    /// previously admitted positive observations. Length equals alarm threshold.
    pub inspection_probability_by_prior_positive_count: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AospcBernoulliReportV1 {
    pub schema: String,
    pub episode_id: String,
    pub input_sha256: String,
    pub status: AospcEvaluationStatusV1,
    pub selection_class: AospcSelectionClassV1,
    pub indeterminate_reason: Option<String>,
    pub horizon_wafers: u64,
    pub alarm_positive_count_threshold: u64,
    pub in_control_false_alarm_probability_by_horizon: Option<f64>,
    pub in_control_survival_probability_by_horizon: Option<f64>,
    /// E[min(T_alarm, T_horizon)] in physical wafer steps, with alarm absorbing.
    pub expected_exposure_wafers_until_alarm_or_horizon: Option<f64>,
    /// Expected physical inspections before alarm or horizon.
    pub expected_inspections_until_alarm_or_horizon: Option<f64>,
    /// Probability of a false alarm before the declared change point.
    pub pre_change_false_alarm_probability: Option<f64>,
    /// Probability of an alarm after the change point conditional on no
    /// pre-change alarm. This is conditional power for this finite episode.
    pub post_change_detection_probability_given_survival: Option<f64>,
    /// Expected post-change wafer exposure until alarm or horizon, conditional
    /// on surviving to the change point.
    pub expected_post_change_exposure_wafers_until_alarm_or_horizon: Option<f64>,
    /// Expected post-change physical inspections under the same conditioning.
    pub expected_post_change_inspections_until_alarm_or_horizon: Option<f64>,
    pub survival_probability_at_change_point: Option<f64>,
    pub zero_inspection_probability_state_count: usize,
    /// This reference assumes immediate, perfectly qualified labels.
    pub delayed_feedback_modeled: bool,
    pub source_authority_authenticated: bool,
    pub physical_measurement_qualified: bool,
    pub report_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Error)]
#[error("{0}")]
pub struct AospcBenchmarkErrorV1(pub String);

fn require_text(value: &str, field: &str) -> Result<(), AospcBenchmarkErrorV1> {
    if value.trim().is_empty() {
        return Err(AospcBenchmarkErrorV1(format!(
            "{field}: expected non-empty text"
        )));
    }
    Ok(())
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn json_sha256<T: Serialize + ?Sized>(value: &T) -> Result<String, AospcBenchmarkErrorV1> {
    let bytes = serde_json::to_vec(value).map_err(|error| {
        AospcBenchmarkErrorV1(format!("canonical JSON serialization failed: {error}"))
    })?;
    Ok(sha256_hex(&bytes))
}

fn input_digest(input: &AospcBernoulliInputV1) -> Result<String, AospcBenchmarkErrorV1> {
    json_sha256(input)
}

fn report_digest(report: &AospcBernoulliReportV1) -> Result<String, AospcBenchmarkErrorV1> {
    let mut canonical = report.clone();
    canonical.report_sha256.clear();
    json_sha256(&canonical)
}

fn valid_probability(value: f64) -> bool {
    value.is_finite() && (0.0..=1.0).contains(&value)
}

fn validate_input(input: &AospcBernoulliInputV1) -> Result<(), AospcBenchmarkErrorV1> {
    if input.schema != AOSPC_INPUT_SCHEMA_V1 {
        return Err(AospcBenchmarkErrorV1("input.schema: unsupported".into()));
    }
    require_text(&input.episode_id, "input.episode_id")?;
    require_text(&input.selection_policy_id, "input.selection_policy_id")?;
    if input.selection_policy_revision == 0
        || input.horizon_wafers == 0
        || input.alarm_positive_count_threshold == 0
    {
        return Err(AospcBenchmarkErrorV1(
            "policy revision, exposure horizon and alarm threshold must be positive".into(),
        ));
    }
    let threshold = usize::try_from(input.alarm_positive_count_threshold)
        .map_err(|_| AospcBenchmarkErrorV1("alarm threshold exceeds platform capacity".into()))?;
    if input.inspection_probability_by_prior_positive_count.len() != threshold {
        return Err(AospcBenchmarkErrorV1(
            "inspection policy length must equal alarm_positive_count_threshold".into(),
        ));
    }
    if !valid_probability(input.in_control_positive_probability) {
        return Err(AospcBenchmarkErrorV1(
            "in_control_positive_probability must be finite and in [0,1]".into(),
        ));
    }
    for (index, probability) in input
        .inspection_probability_by_prior_positive_count
        .iter()
        .enumerate()
    {
        if !valid_probability(*probability) {
            return Err(AospcBenchmarkErrorV1(format!(
                "inspection_probability_by_prior_positive_count[{index}] must be finite and in [0,1]"
            )));
        }
    }
    match (
        input.out_of_control_positive_probability,
        input.change_point_wafer,
    ) {
        (None, None) => {}
        (Some(probability), Some(change_point))
            if valid_probability(probability)
                && change_point > 0
                && change_point <= input.horizon_wafers => {}
        (Some(_), Some(_)) => {
            return Err(AospcBenchmarkErrorV1(
                "alternative probability and change point are outside their valid domains".into(),
            ));
        }
        _ => {
            return Err(AospcBenchmarkErrorV1(
                "out-of-control probability and change point must be supplied together".into(),
            ));
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default)]
struct StepOutcome {
    alarm_probability: f64,
    expected_inspections: f64,
    expected_exposure_steps: f64,
}

/// Advances an unnormalised no-alarm state distribution by one physical wafer.
///
/// State k is the probability of having observed exactly k positive results
/// and not yet crossing the threshold. The selection decision is predictable:
/// pi[k] is chosen before the current Bernoulli outcome is revealed.
fn advance_one_wafer(
    state: &[f64],
    positive_probability: f64,
    inspection_policy: &[f64],
) -> Result<(Vec<f64>, StepOutcome), AospcBenchmarkErrorV1> {
    if state.len() != inspection_policy.len() {
        return Err(AospcBenchmarkErrorV1(
            "internal state/policy dimensions differ".into(),
        ));
    }
    let threshold = state.len();
    let mut next = vec![0.0; threshold];
    let mut outcome = StepOutcome::default();

    for (positive_count, mass) in state.iter().copied().enumerate() {
        if !mass.is_finite() || mass < 0.0 {
            return Err(AospcBenchmarkErrorV1(
                "internal DP state contains invalid probability mass".into(),
            ));
        }
        let inspection_probability = inspection_policy[positive_count];
        outcome.expected_exposure_steps += mass;
        outcome.expected_inspections += mass * inspection_probability;

        let no_inspection = mass * (1.0 - inspection_probability);
        let inspected_negative =
            mass * inspection_probability * (1.0 - positive_probability);
        let inspected_positive = mass * inspection_probability * positive_probability;

        next[positive_count] += no_inspection + inspected_negative;
        if positive_count + 1 == threshold {
            outcome.alarm_probability += inspected_positive;
        } else {
            next[positive_count + 1] += inspected_positive;
        }
    }

    if !outcome.alarm_probability.is_finite()
        || !outcome.expected_inspections.is_finite()
        || !outcome.expected_exposure_steps.is_finite()
        || next.iter().any(|mass| !mass.is_finite())
    {
        return Err(AospcBenchmarkErrorV1(
            "dynamic-programming transition produced non-finite probability mass".into(),
        ));
    }

    Ok((next, outcome))
}

fn run_null_episode(
    horizon_wafers: u64,
    positive_probability: f64,
    inspection_policy: &[f64],
) -> Result<(f64, f64, f64, f64), AospcBenchmarkErrorV1> {
    let threshold = inspection_policy.len();
    let mut state = vec![0.0; threshold];
    state[0] = 1.0;
    let mut alarm_probability = 0.0;
    let mut expected_inspections = 0.0;
    let mut expected_exposure = 0.0;

    for _ in 0..horizon_wafers {
        let (next, step) =
            advance_one_wafer(&state, positive_probability, inspection_policy)?;
        alarm_probability += step.alarm_probability;
        expected_inspections += step.expected_inspections;
        expected_exposure += step.expected_exposure_steps;
        state = next;
    }

    let survival_probability = state.iter().sum::<f64>();
    let mass_total = alarm_probability + survival_probability;
    if (mass_total - 1.0).abs() > 1.0e-9 {
        return Err(AospcBenchmarkErrorV1(
            "dynamic-programming mass conservation failed".into(),
        ));
    }
    Ok((
        alarm_probability,
        survival_probability,
        expected_inspections,
        expected_exposure,
    ))
}

fn post_change_detection_probability(
    horizon_wafers: u64,
    change_point_wafer: u64,
    in_control_probability: f64,
    out_of_control_probability: f64,
    inspection_policy: &[f64],
) -> Result<(f64, Option<f64>, f64, Option<f64>, Option<f64>), AospcBenchmarkErrorV1> {
    let threshold = inspection_policy.len();
    let mut state = vec![0.0; threshold];
    state[0] = 1.0;
    let mut pre_change_alarm = 0.0;

    // The alternative starts on the one-based change-point wafer.
    for _ in 0..(change_point_wafer - 1) {
        let (next, step) =
            advance_one_wafer(&state, in_control_probability, inspection_policy)?;
        pre_change_alarm += step.alarm_probability;
        state = next;
    }
    let survival_at_change = state.iter().sum::<f64>();
    if survival_at_change <= 0.0 {
        // Conditional post-change quantities are undefined when no path
        // survives to the change point; never report a fabricated zero delay.
        return Ok((pre_change_alarm, None, survival_at_change, None, None));
    }

    let mut post_change_alarm = 0.0;
    let mut post_change_expected_exposure = 0.0;
    let mut post_change_expected_inspections = 0.0;
    for _ in change_point_wafer..=horizon_wafers {
        let (next, step) =
            advance_one_wafer(&state, out_of_control_probability, inspection_policy)?;
        post_change_alarm += step.alarm_probability;
        post_change_expected_exposure += step.expected_exposure_steps;
        post_change_expected_inspections += step.expected_inspections;
        state = next;
    }
    let conditional_detection =
        Some((post_change_alarm / survival_at_change).clamp(0.0, 1.0));
    let conditional_expected_exposure =
        Some(post_change_expected_exposure / survival_at_change);
    let conditional_expected_inspections =
        Some(post_change_expected_inspections / survival_at_change);
    Ok((
        pre_change_alarm,
        conditional_detection,
        survival_at_change,
        conditional_expected_exposure,
        conditional_expected_inspections,
    ))
}

fn finish_report(
    mut report: AospcBernoulliReportV1,
) -> Result<AospcBernoulliReportV1, AospcBenchmarkErrorV1> {
    report.report_sha256 = report_digest(&report)?;
    Ok(report)
}

/// Computes exact finite-horizon alarm behavior for a Bernoulli monitor under
/// a predictable state-dependent inspection policy.
///
/// Current-proxy, MNAR, and unknown/incomplete selection classes return
/// UNIDENTIFIABLE. The v0.1 evaluator assumes immediate and perfectly qualified
/// labels, and does not claim a population guarantee from selected observations.
pub fn evaluate_aospc_bernoulli_v1(
    input: &AospcBernoulliInputV1,
) -> Result<AospcBernoulliReportV1, AospcBenchmarkErrorV1> {
    validate_input(input)?;
    let input_sha256 = input_digest(input)?;
    let zero_inspection_probability_state_count = input
        .inspection_probability_by_prior_positive_count
        .iter()
        .filter(|probability| **probability == 0.0)
        .count();

    let mut report = AospcBernoulliReportV1 {
        schema: AOSPC_REPORT_SCHEMA_V1.into(),
        episode_id: input.episode_id.clone(),
        input_sha256,
        status: AospcEvaluationStatusV1::Unidentifiable,
        selection_class: input.selection_class,
        indeterminate_reason: None,
        horizon_wafers: input.horizon_wafers,
        alarm_positive_count_threshold: input.alarm_positive_count_threshold,
        in_control_false_alarm_probability_by_horizon: None,
        in_control_survival_probability_by_horizon: None,
        expected_exposure_wafers_until_alarm_or_horizon: None,
        expected_inspections_until_alarm_or_horizon: None,
        pre_change_false_alarm_probability: None,
        post_change_detection_probability_given_survival: None,
        expected_post_change_exposure_wafers_until_alarm_or_horizon: None,
        expected_post_change_inspections_until_alarm_or_horizon: None,
        survival_probability_at_change_point: None,
        zero_inspection_probability_state_count,
        delayed_feedback_modeled: false,
        source_authority_authenticated: false,
        physical_measurement_qualified: false,
        report_sha256: String::new(),
    };

    if input.selection_class != AospcSelectionClassV1::PredictablePastOnly {
        report.indeterminate_reason = Some(match input.selection_class {
            AospcSelectionClassV1::CurrentProxyUnmodeled =>
                "current-wafer proxy selection requires a qualified conditional outcome model".into(),
            AospcSelectionClassV1::OutcomeDependentOrUnknown =>
                "outcome-dependent or MNAR selection is not identifiable under the v0.1 contract".into(),
            AospcSelectionClassV1::InventoryIncomplete =>
                "selection policy/event inventory is incomplete".into(),
            AospcSelectionClassV1::PredictablePastOnly => unreachable!(),
        });
        return finish_report(report);
    }

    let (false_alarm, survival, expected_inspections, expected_exposure) =
        run_null_episode(
            input.horizon_wafers,
            input.in_control_positive_probability,
            &input.inspection_probability_by_prior_positive_count,
        )?;
    report.status = AospcEvaluationStatusV1::Evaluated;
    report.in_control_false_alarm_probability_by_horizon = Some(false_alarm);
    report.in_control_survival_probability_by_horizon = Some(survival);
    report.expected_exposure_wafers_until_alarm_or_horizon = Some(expected_exposure);
    report.expected_inspections_until_alarm_or_horizon = Some(expected_inspections);

    if let (Some(alternative_probability), Some(change_point)) = (
        input.out_of_control_positive_probability,
        input.change_point_wafer,
    ) {
        let (
            pre_false_alarm,
            post_detection,
            survival_at_change,
            expected_post_change_exposure,
            expected_post_change_inspections,
        ) = post_change_detection_probability(
                input.horizon_wafers,
                change_point,
                input.in_control_positive_probability,
                alternative_probability,
                &input.inspection_probability_by_prior_positive_count,
            )?;
        report.pre_change_false_alarm_probability = Some(pre_false_alarm);
        report.post_change_detection_probability_given_survival = Some(post_detection);
        report.expected_post_change_exposure_wafers_until_alarm_or_horizon =
            Some(expected_post_change_exposure);
        report.expected_post_change_inspections_until_alarm_or_horizon =
            Some(expected_post_change_inspections);
        report.survival_probability_at_change_point = Some(survival_at_change);
    }

    finish_report(report)
}

/// Independent deterministic replay of the supplied report from its input.
pub fn verify_aospc_bernoulli_report_v1(
    input: &AospcBernoulliInputV1,
    supplied: &AospcBernoulliReportV1,
) -> Result<(), AospcBenchmarkErrorV1> {
    let expected = evaluate_aospc_bernoulli_v1(input)?;
    if &expected != supplied {
        return Err(AospcBenchmarkErrorV1(
            "supplied AOSPC report differs from deterministic replay".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(
        selection_probability_by_prior_positive_count: Vec<f64>,
    ) -> AospcBernoulliInputV1 {
        AospcBernoulliInputV1 {
            schema: AOSPC_INPUT_SCHEMA_V1.into(),
            episode_id: "aospc-fixed-bernoulli-v1".into(),
            selection_policy_id: "predictable-policy".into(),
            selection_policy_revision: 1,
            selection_class: AospcSelectionClassV1::PredictablePastOnly,
            horizon_wafers: 100,
            alarm_positive_count_threshold: u64::try_from(
                selection_probability_by_prior_positive_count.len(),
            )
            .unwrap(),
            in_control_positive_probability: 0.01,
            out_of_control_positive_probability: None,
            change_point_wafer: None,
            inspection_probability_by_prior_positive_count,
        }
    }

    #[test]
    fn fixed_rate_matches_closed_form_thinned_binomial_tail() {
        let candidate = input(vec![0.5, 0.5, 0.5]);
        let report = evaluate_aospc_bernoulli_v1(&candidate).unwrap();
        let q: f64 = 0.5 * 0.01;
        let p_zero = (1.0 - q).powi(100);
        let p_one = 100.0 * q * (1.0 - q).powi(99);
        let p_two = 4_950.0 * q.powi(2) * (1.0 - q).powi(98);
        let exact = 1.0 - p_zero - p_one - p_two;
        let actual = report.in_control_false_alarm_probability_by_horizon.unwrap();
        assert!((actual - exact).abs() < 1.0e-12);
        assert_eq!(report.status, AospcEvaluationStatusV1::Evaluated);
    }

    /// Independent closed form for threshold=2 under pi(0)=a and pi(1)=b.
    /// State 0 survives one wafer with x=1-a*p; state 1 survives with y=1-b*p.
    /// This does not call the production dynamic-programming transition.
    fn threshold_two_closed_form(
        horizon: u64,
        positive_probability: f64,
        pi_zero: f64,
        pi_one: f64,
    ) -> f64 {
        let x = 1.0 - pi_zero * positive_probability;
        let y = 1.0 - pi_one * positive_probability;
        let x_t = x.powf(horizon as f64);
        let y_t = y.powf(horizon as f64);
        let state_one = if (pi_one - pi_zero).abs() <= f64::EPSILON {
            horizon as f64 * pi_zero * positive_probability
                * x.powf(horizon.saturating_sub(1) as f64)
        } else {
            pi_zero / (pi_one - pi_zero) * (x_t - y_t)
        };
        1.0 - x_t - state_one
    }

    #[test]
    fn adaptive_inspection_policy_changes_exposure_clock_alarm_probability() {
        let constant = evaluate_aospc_bernoulli_v1(&input(vec![0.1, 0.1])).unwrap();
        let escalating = evaluate_aospc_bernoulli_v1(&input(vec![0.1, 0.8])).unwrap();
        let constant_alarm = constant.in_control_false_alarm_probability_by_horizon.unwrap();
        let escalating_alarm = escalating.in_control_false_alarm_probability_by_horizon.unwrap();
        assert!((constant_alarm - threshold_two_closed_form(100, 0.01, 0.1, 0.1)).abs() < 1.0e-12);
        assert!((escalating_alarm - threshold_two_closed_form(100, 0.01, 0.1, 0.8)).abs() < 1.0e-12);
        assert!(escalating_alarm > constant_alarm);
        assert!(
            escalating.expected_inspections_until_alarm_or_horizon.unwrap()
                > constant.expected_inspections_until_alarm_or_horizon.unwrap()
        );
    }

    /// Independent closed form for a threshold-two monitor with two
    /// inspection probabilities (before/after the first positive).
    fn threshold_two_change_point_closed_form(
        horizon: u64,
        change_point: u64,
        p0: f64,
        p1: f64,
        pi_zero: f64,
        pi_one: f64,
    ) -> (f64, f64, f64, f64, f64) {
        let geometric_sum = |ratio: f64, count: u64| {
            if (1.0 - ratio).abs() <= f64::EPSILON {
                count as f64
            } else {
                (1.0 - ratio.powf(count as f64)) / (1.0 - ratio)
            }
        };

        let pre_count = change_point - 1;
        let x0 = 1.0 - pi_zero * p0;
        let y0 = 1.0 - pi_one * p0;
        let pre_state_zero = x0.powf(pre_count as f64);
        let pre_state_one = if (pi_one - pi_zero).abs() <= f64::EPSILON {
            pre_count as f64 * pi_zero * p0
                * x0.powf(pre_count.saturating_sub(1) as f64)
        } else {
            pi_zero / (pi_one - pi_zero)
                * (pre_state_zero - y0.powf(pre_count as f64))
        };
        let survival_at_change = pre_state_zero + pre_state_one;
        let pre_change_alarm = 1.0 - survival_at_change;

        let post_count = horizon - change_point + 1;
        let x1 = 1.0 - pi_zero * p1;
        let y1 = 1.0 - pi_one * p1;
        let first_positive = pi_zero * p1;
        let x_power = x1.powf(post_count as f64);
        let y_power = y1.powf(post_count as f64);
        let state_zero_end = pre_state_zero * x_power;
        let state_one_end = pre_state_one * y_power
            + pre_state_zero * first_positive * (x_power - y_power) / (x1 - y1);
        let detection_given_survival =
            1.0 - (state_zero_end + state_one_end) / survival_at_change;

        let sum_x = geometric_sum(x1, post_count);
        let sum_y = geometric_sum(y1, post_count);
        let sum_state_zero = pre_state_zero * sum_x;
        let sum_state_one = pre_state_one * sum_y
            + pre_state_zero * first_positive * (sum_x - sum_y) / (x1 - y1);
        let expected_exposure_given_survival =
            (sum_state_zero + sum_state_one) / survival_at_change;
        let expected_inspections_given_survival =
            (pi_zero * sum_state_zero + pi_one * sum_state_one) / survival_at_change;

        (
            pre_change_alarm,
            survival_at_change,
            detection_given_survival,
            expected_exposure_given_survival,
            expected_inspections_given_survival,
        )
    }

    #[test]
    fn post_change_detection_is_conditioned_on_surviving_prechange() {
        let mut candidate = input(vec![0.1, 0.8]);
        candidate.horizon_wafers = 100;
        candidate.in_control_positive_probability = 0.01;
        candidate.out_of_control_positive_probability = Some(0.2);
        candidate.change_point_wafer = Some(51);
        let report = evaluate_aospc_bernoulli_v1(&candidate).unwrap();
        let (pre_alarm, survival, detection, expected_exposure, expected_inspections) =
            threshold_two_change_point_closed_form(100, 51, 0.01, 0.2, 0.1, 0.8);
        assert!(
            (report.pre_change_false_alarm_probability.unwrap() - pre_alarm).abs() < 1.0e-12
        );
        assert!(
            (report.survival_probability_at_change_point.unwrap() - survival).abs() < 1.0e-12
        );
        assert!(
            (report.post_change_detection_probability_given_survival.unwrap() - detection).abs()
                < 1.0e-12
        );
        assert!(
            (report.expected_post_change_exposure_wafers_until_alarm_or_horizon.unwrap()
                - expected_exposure)
                .abs()
                < 1.0e-12
        );
        assert!(
            (report.expected_post_change_inspections_until_alarm_or_horizon.unwrap()
                - expected_inspections)
                .abs()
                < 1.0e-12
        );
        assert!((detection - 0.6007302877697962).abs() < 1.0e-12);
        assert!((expected_exposure - 34.25450811086638).abs() < 1.0e-12);
        assert!((expected_inspections - 6.053645820079496).abs() < 1.0e-12);
    }

    #[test]
    fn post_change_conditional_metrics_are_undefined_when_every_path_already_alarm() {
        let mut candidate = input(vec![1.0, 1.0]);
        candidate.horizon_wafers = 10;
        candidate.in_control_positive_probability = 1.0;
        candidate.out_of_control_positive_probability = Some(0.5);
        candidate.change_point_wafer = Some(3);
        let report = evaluate_aospc_bernoulli_v1(&candidate).unwrap();
        assert_eq!(report.pre_change_false_alarm_probability, Some(1.0));
        assert_eq!(report.survival_probability_at_change_point, Some(0.0));
        assert_eq!(report.post_change_detection_probability_given_survival, None);
        assert_eq!(
            report.expected_post_change_exposure_wafers_until_alarm_or_horizon,
            None
        );
        assert_eq!(
            report.expected_post_change_inspections_until_alarm_or_horizon,
            None
        );
    }

    #[test]
    fn current_proxy_selection_is_unidentifiable_without_conditional_model() {
        let mut candidate = input(vec![0.5, 0.5, 0.5]);
        candidate.selection_class = AospcSelectionClassV1::CurrentProxyUnmodeled;
        let report = evaluate_aospc_bernoulli_v1(&candidate).unwrap();
        assert_eq!(report.status, AospcEvaluationStatusV1::Unidentifiable);
        assert_eq!(report.in_control_false_alarm_probability_by_horizon, None);
    }

    #[test]
    fn outcome_dependent_selection_is_not_silently_weighted() {
        let mut candidate = input(vec![0.5, 0.5, 0.5]);
        candidate.selection_class = AospcSelectionClassV1::OutcomeDependentOrUnknown;
        let report = evaluate_aospc_bernoulli_v1(&candidate).unwrap();
        assert_eq!(report.status, AospcEvaluationStatusV1::Unidentifiable);
        assert!(report.indeterminate_reason.is_some());
    }

    #[test]
    fn incomplete_policy_inventory_is_unidentifiable() {
        let mut candidate = input(vec![0.5, 0.5, 0.5]);
        candidate.selection_class = AospcSelectionClassV1::InventoryIncomplete;
        let report = evaluate_aospc_bernoulli_v1(&candidate).unwrap();
        assert_eq!(report.status, AospcEvaluationStatusV1::Unidentifiable);
    }

    #[test]
    fn zero_inspection_probability_is_reported_not_hidden() {
        let report = evaluate_aospc_bernoulli_v1(&input(vec![0.0, 0.5, 0.5])).unwrap();
        assert_eq!(report.zero_inspection_probability_state_count, 1);
        assert_eq!(report.expected_inspections_until_alarm_or_horizon, Some(0.0));
        assert_eq!(report.in_control_false_alarm_probability_by_horizon, Some(0.0));
        assert_eq!(report.in_control_survival_probability_by_horizon, Some(1.0));
    }

    #[test]
    fn invalid_policy_probabilities_and_clock_domains_reject() {
        let mut invalid_probability = input(vec![0.5, 0.5]);
        invalid_probability.inspection_probability_by_prior_positive_count[1] = 1.1;
        assert!(evaluate_aospc_bernoulli_v1(&invalid_probability).is_err());

        let mut invalid_change = input(vec![0.5, 0.5]);
        invalid_change.out_of_control_positive_probability = Some(0.2);
        invalid_change.change_point_wafer = Some(101);
        assert!(evaluate_aospc_bernoulli_v1(&invalid_change).is_err());
    }

    #[test]
    fn deterministic_report_replay_detects_tampering() {
        let candidate = input(vec![0.5, 0.5, 0.5]);
        let report = evaluate_aospc_bernoulli_v1(&candidate).unwrap();
        verify_aospc_bernoulli_report_v1(&candidate, &report).unwrap();
        let mut tampered = report;
        tampered.in_control_false_alarm_probability_by_horizon = Some(0.0);
        assert!(verify_aospc_bernoulli_report_v1(&candidate, &tampered).is_err());
    }
}
