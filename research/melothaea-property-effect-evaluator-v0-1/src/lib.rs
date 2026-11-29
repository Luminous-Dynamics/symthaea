#![forbid(unsafe_code)]

//! Independent, task-relative evaluation of a declared musical property effect.
//!
//! This crate consumes validated intervention bindings and independently
//! prepared paired measurement summaries. It does not execute interventions,
//! decode PCM, estimate confidence intervals, or authenticate annotators.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::error::Error;
use std::fmt;

const CASE_SCHEMA: &str = "mel-hear-022-property-effect-case-v0.1";
const REPORT_SCHEMA: &str = "mel-hear-022-property-effect-report-v0.1";
const EPS: f64 = 1.0e-9;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpectedEffectV1 {
    Invariant,
    Equivariant,
    NonInvariant,
    NotEstimable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceAdequacyV1 {
    Sufficient,
    Underpowered,
    OutOfDomain,
    NotEstimable,
    Invalid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DispositionV1 {
    Supported,
    Contradicted,
    Ambiguous,
    NotEstimable,
    Invalid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasonCodeV1 {
    IntervalWithinEquivalenceBounds,
    IntervalOutsideEquivalenceBounds,
    IntervalCrossesEquivalenceBoundary,
    IntervalMatchesEquivarianceMap,
    IntervalContradictsEquivarianceMap,
    IntervalCrossesEquivarianceTolerance,
    DeclaredNotEstimable,
    EvidenceUnderpowered,
    EvidenceOutOfDomain,
    EvidenceNotEstimable,
    EvidenceInvalid,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WindowBindingV1 {
    pub artifact_sha256: String,
    pub window_receipt_sha256: String,
    pub start_sample: u64,
    pub end_sample: u64,
    pub sample_rate_hz: u32,
    pub channel_count: u16,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InterventionBindingV1 {
    pub manifest_sha256: String,
    pub execution_receipt_sha256: String,
    /// Output of the MEL-HEAR-012 validator, not a replacement for it.
    pub validation_report_sha256: String,
    pub target_property_id: String,
    pub source_audio_sha256: String,
    pub output_audio_sha256: String,
    pub declared_effect: ExpectedEffectV1,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionRuleV1 {
    /// Required for invariant and non-invariant claims.
    pub equivalence_margin: Option<f64>,
    /// Required for equivariant claims.
    pub expected_delta: Option<f64>,
    pub equivariance_tolerance: Option<f64>,
    /// Required inferential confidence level, registered before acquisition.
    pub required_confidence_level: Option<f64>,
    /// Preregistered authority and rule before measurement acquisition.
    pub margin_authority_sha256: String,
    pub preregistration_protocol_sha256: String,
    pub registered_at_unix_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasurementSummaryV1 {
    pub property_id: String,
    pub unit: String,
    pub measurement_scale: String,
    pub source_window_receipt_sha256: String,
    pub output_window_receipt_sha256: String,
    pub method_id: String,
    pub method_sha256: String,
    pub configuration_sha256: String,
    pub calibration_sha256: String,
    pub uncertainty_method_sha256: String,
    /// Binds the upstream clustered/dependent-sample inference design.
    pub dependence_design_sha256: String,
    pub selection_protocol_sha256: String,
    pub is_preregistered_primary: bool,
    pub evidence_adequacy: EvidenceAdequacyV1,
    pub source_estimate: Option<f64>,
    pub output_estimate: Option<f64>,
    pub paired_delta_estimate: Option<f64>,
    pub confidence_interval_low: Option<f64>,
    pub confidence_interval_high: Option<f64>,
    pub confidence_level: Option<f64>,
    pub observation_count: u64,
    pub effective_sample_size: Option<f64>,
    pub independent_work_count: u32,
    pub independent_performer_session_count: u32,
    pub acquired_at_unix_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PropertyEffectCaseV1 {
    pub schema_version: String,
    pub case_id: String,
    pub property_id: String,
    pub canonical_query_sha256: String,
    pub unit: String,
    pub measurement_scale: String,
    pub expected_effect: ExpectedEffectV1,
    pub intervention: InterventionBindingV1,
    pub source_window: WindowBindingV1,
    pub output_window: WindowBindingV1,
    pub decision_rule: DecisionRuleV1,
    pub measurement: MeasurementSummaryV1,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssessmentPayloadV1 {
    pub schema_version: String,
    pub case_id: String,
    pub property_id: String,
    pub expected_effect: ExpectedEffectV1,
    pub disposition: DispositionV1,
    pub reason: ReasonCodeV1,
    pub canonical_query_sha256: String,
    pub intervention_manifest_sha256: String,
    pub intervention_execution_receipt_sha256: String,
    pub intervention_validation_report_sha256: String,
    pub source_window_receipt_sha256: String,
    pub output_window_receipt_sha256: String,
    pub source_window_support: (u64, u64),
    pub source_window_sample_rate_hz: u32,
    pub source_window_channel_count: u16,
    pub output_window_support: (u64, u64),
    pub output_window_sample_rate_hz: u32,
    pub output_window_channel_count: u16,
    pub preregistration_protocol_sha256: String,
    pub margin_authority_sha256: String,
    pub measurement_method_id: String,
    pub measurement_configuration_sha256: String,
    pub uncertainty_method_sha256: String,
    pub dependence_design_sha256: String,
    pub selection_protocol_sha256: String,
    pub required_confidence_level: Option<f64>,
    pub measurement_acquired_at_unix_ms: u64,
    pub evidence_adequacy: EvidenceAdequacyV1,
    pub is_preregistered_primary: bool,
    pub observation_count: u64,
    pub effective_sample_size: Option<f64>,
    pub independent_work_count: u32,
    pub independent_performer_session_count: u32,
    pub source_estimate: Option<f64>,
    pub output_estimate: Option<f64>,
    pub observed_delta: Option<f64>,
    pub confidence_interval_low: Option<f64>,
    pub confidence_interval_high: Option<f64>,
    pub confidence_level: Option<f64>,
    pub equivalence_margin: Option<f64>,
    pub expected_delta: Option<f64>,
    pub equivariance_tolerance: Option<f64>,
    pub unit: String,
    pub method_sha256: String,
    pub calibration_sha256: String,
    pub source_audio_sha256: String,
    pub output_audio_sha256: String,
    pub claim_boundary: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvaluationReportV1 {
    pub assessment: AssessmentPayloadV1,
    pub report_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvaluationError {
    InvalidSchema,
    InvalidIdentifier(&'static str),
    InvalidDigest(&'static str),
    BindingMismatch(&'static str),
    InvalidWindow(&'static str),
    InvalidDecisionRule,
    RegistrationAfterAcquisition,
    InvalidStatisticalSummary,
    MissingStatisticalSummary,
    NonFiniteValue,
    ArithmeticOverflow,
    JsonSerialization,
}

impl fmt::Display for EvaluationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSchema => write!(f, "unsupported property-effect schema"),
            Self::InvalidIdentifier(field) => write!(f, "{field} must not be empty"),
            Self::InvalidDigest(field) => write!(f, "{field} must be lowercase SHA-256"),
            Self::BindingMismatch(field) => write!(f, "{field} does not match its bound evidence"),
            Self::InvalidWindow(field) => write!(f, "{field} is not a valid half-open sample window"),
            Self::InvalidDecisionRule => write!(f, "decision rule does not match the declared effect"),
            Self::RegistrationAfterAcquisition => write!(f, "decision rule was registered after measurement acquisition"),
            Self::InvalidStatisticalSummary => write!(f, "paired measurement summary or confidence interval is inconsistent"),
            Self::MissingStatisticalSummary => write!(f, "sufficient evidence requires a complete paired statistical summary"),
            Self::NonFiniteValue => write!(f, "statistical values must be finite"),
            Self::ArithmeticOverflow => write!(f, "paired delta arithmetic overflowed"),
            Self::JsonSerialization => write!(f, "assessment could not be canonically serialized"),
        }
    }
}

impl Error for EvaluationError {}

fn check_id(value: &str, field: &'static str) -> Result<(), EvaluationError> {
    if value.trim().is_empty() {
        Err(EvaluationError::InvalidIdentifier(field))
    } else {
        Ok(())
    }
}

fn check_digest(value: &str, field: &'static str) -> Result<(), EvaluationError> {
    if value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        Ok(())
    } else {
        Err(EvaluationError::InvalidDigest(field))
    }
}

fn finite(value: f64) -> Result<(), EvaluationError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(EvaluationError::NonFiniteValue)
    }
}

fn near(left: f64, right: f64) -> bool {
    (left - right).abs() <= EPS * (1.0 + left.abs().max(right.abs()))
}

fn validate_window(window: &WindowBindingV1, field: &'static str) -> Result<(), EvaluationError> {
    check_digest(&window.artifact_sha256, "window.artifact_sha256")?;
    check_digest(&window.window_receipt_sha256, "window.window_receipt_sha256")?;
    if window.start_sample >= window.end_sample
        || window.sample_rate_hz == 0
        || window.channel_count == 0
    {
        return Err(EvaluationError::InvalidWindow(field));
    }
    Ok(())
}

fn validate_decision_rule(case: &PropertyEffectCaseV1) -> Result<(), EvaluationError> {
    check_digest(
        &case.decision_rule.margin_authority_sha256,
        "margin_authority_sha256",
    )?;
    check_digest(
        &case.decision_rule.preregistration_protocol_sha256,
        "preregistration_protocol_sha256",
    )?;

    match case.expected_effect {
        ExpectedEffectV1::Invariant | ExpectedEffectV1::NonInvariant => {
            let margin = case
                .decision_rule
                .equivalence_margin
                .ok_or(EvaluationError::InvalidDecisionRule)?;
            let confidence = case.decision_rule.required_confidence_level
                .ok_or(EvaluationError::InvalidDecisionRule)?;
            finite(margin)?;
            finite(confidence)?;
            if margin <= 0.0
                || !(0.0 < confidence && confidence < 1.0)
                || case.decision_rule.expected_delta.is_some()
                || case.decision_rule.equivariance_tolerance.is_some()
            {
                return Err(EvaluationError::InvalidDecisionRule);
            }
        }
        ExpectedEffectV1::Equivariant => {
            let expected = case
                .decision_rule
                .expected_delta
                .ok_or(EvaluationError::InvalidDecisionRule)?;
            let tolerance = case
                .decision_rule
                .equivariance_tolerance
                .ok_or(EvaluationError::InvalidDecisionRule)?;
            let confidence = case.decision_rule.required_confidence_level
                .ok_or(EvaluationError::InvalidDecisionRule)?;
            finite(expected)?;
            finite(confidence)?;
            finite(tolerance)?;
            if tolerance <= 0.0
                || !(0.0 < confidence && confidence < 1.0)
                || case.decision_rule.equivalence_margin.is_some() {
                return Err(EvaluationError::InvalidDecisionRule);
            }
        }
        ExpectedEffectV1::NotEstimable => {
            if case.decision_rule.equivalence_margin.is_some()
                || case.decision_rule.expected_delta.is_some()
                || case.decision_rule.equivariance_tolerance.is_some()
                || case.decision_rule.required_confidence_level.is_some()
            {
                return Err(EvaluationError::InvalidDecisionRule);
            }
        }
    }
    Ok(())
}

fn validate_case(case: &PropertyEffectCaseV1) -> Result<(), EvaluationError> {
    if case.schema_version != CASE_SCHEMA {
        return Err(EvaluationError::InvalidSchema);
    }
    for (value, field) in [
        (case.case_id.as_str(), "case_id"),
        (case.property_id.as_str(), "property_id"),
        (case.unit.as_str(), "unit"),
        (case.measurement_scale.as_str(), "measurement_scale"),
        (case.measurement.property_id.as_str(), "measurement.property_id"),
        (case.measurement.unit.as_str(), "measurement.unit"),
        (case.measurement.measurement_scale.as_str(), "measurement.measurement_scale"),
        (case.measurement.method_id.as_str(), "measurement.method_id"),
        (case.intervention.target_property_id.as_str(), "intervention.target_property_id"),
    ] {
        check_id(value, field)?;
    }
    for (value, field) in [
        (case.canonical_query_sha256.as_str(), "canonical_query_sha256"),
        (case.intervention.manifest_sha256.as_str(), "intervention.manifest_sha256"),
        (case.intervention.execution_receipt_sha256.as_str(), "intervention.execution_receipt_sha256"),
        (case.intervention.validation_report_sha256.as_str(), "intervention.validation_report_sha256"),
        (case.intervention.source_audio_sha256.as_str(), "intervention.source_audio_sha256"),
        (case.intervention.output_audio_sha256.as_str(), "intervention.output_audio_sha256"),
        (case.measurement.method_sha256.as_str(), "measurement.method_sha256"),
        (case.measurement.configuration_sha256.as_str(), "measurement.configuration_sha256"),
        (case.measurement.calibration_sha256.as_str(), "measurement.calibration_sha256"),
        (case.measurement.uncertainty_method_sha256.as_str(), "measurement.uncertainty_method_sha256"),
        (case.measurement.dependence_design_sha256.as_str(), "measurement.dependence_design_sha256"),
        (case.measurement.selection_protocol_sha256.as_str(), "measurement.selection_protocol_sha256"),
        (case.measurement.source_window_receipt_sha256.as_str(), "measurement.source_window_receipt_sha256"),
        (case.measurement.output_window_receipt_sha256.as_str(), "measurement.output_window_receipt_sha256"),
    ] {
        check_digest(value, field)?;
    }
    if case.expected_effect != case.intervention.declared_effect {
        return Err(EvaluationError::BindingMismatch("intervention.declared_effect"));
    }
    if case.property_id != case.intervention.target_property_id {
        return Err(EvaluationError::BindingMismatch("intervention.target_property_id"));
    }
    if case.intervention.source_audio_sha256 != case.source_window.artifact_sha256 {
        return Err(EvaluationError::BindingMismatch("source audio/window"));
    }
    if case.intervention.output_audio_sha256 != case.output_window.artifact_sha256 {
        return Err(EvaluationError::BindingMismatch("output audio/window"));
    }
    validate_window(&case.source_window, "source_window")?;
    validate_window(&case.output_window, "output_window")?;
    if case.measurement.source_window_receipt_sha256 != case.source_window.window_receipt_sha256 {
        return Err(EvaluationError::BindingMismatch("measurement source window receipt"));
    }
    if case.measurement.output_window_receipt_sha256 != case.output_window.window_receipt_sha256 {
        return Err(EvaluationError::BindingMismatch("measurement output window receipt"));
    }
    if case.property_id != case.measurement.property_id
        || case.unit != case.measurement.unit
        || case.measurement_scale != case.measurement.measurement_scale
    {
        return Err(EvaluationError::BindingMismatch("measurement property or units"));
    }
    if case.measurement.acquired_at_unix_ms == 0
        || case.decision_rule.registered_at_unix_ms == 0
        || !case.measurement.is_preregistered_primary
    {
        return Err(EvaluationError::InvalidDecisionRule);
    }
    if case.decision_rule.registered_at_unix_ms > case.measurement.acquired_at_unix_ms {
        return Err(EvaluationError::RegistrationAfterAcquisition);
    }
    validate_decision_rule(case)?;

    if case.measurement.evidence_adequacy == EvidenceAdequacyV1::Sufficient {
        let source = case.measurement.source_estimate.ok_or(EvaluationError::MissingStatisticalSummary)?;
        let output = case.measurement.output_estimate.ok_or(EvaluationError::MissingStatisticalSummary)?;
        let delta = case.measurement.paired_delta_estimate.ok_or(EvaluationError::MissingStatisticalSummary)?;
        let low = case.measurement.confidence_interval_low.ok_or(EvaluationError::MissingStatisticalSummary)?;
        let high = case.measurement.confidence_interval_high.ok_or(EvaluationError::MissingStatisticalSummary)?;
        let level = case.measurement.confidence_level.ok_or(EvaluationError::MissingStatisticalSummary)?;
        let required_level = case.decision_rule.required_confidence_level.ok_or(EvaluationError::InvalidDecisionRule)?;
        let effective_n = case.measurement.effective_sample_size.ok_or(EvaluationError::MissingStatisticalSummary)?;
        for value in [source, output, delta, low, high, level, required_level, effective_n] {
            finite(value)?;
        }
        if low > delta || delta > high || low > high
            || !(0.0 < level && level < 1.0)
            || !near(level, required_level)
            || effective_n <= 0.0
            || case.measurement.observation_count == 0
            || case.measurement.independent_work_count == 0
            || case.measurement.independent_performer_session_count == 0
            || !near(output - source, delta)
        {
            return Err(EvaluationError::InvalidStatisticalSummary);
        }
        if case.expected_effect == ExpectedEffectV1::Equivariant {
            let expected = case.decision_rule.expected_delta.ok_or(EvaluationError::InvalidDecisionRule)?;
            if !(low - expected).is_finite() || !(high - expected).is_finite() {
                return Err(EvaluationError::ArithmeticOverflow);
            }
        }
    }
    Ok(())
}

fn assess(case: &PropertyEffectCaseV1) -> (DispositionV1, ReasonCodeV1) {
    match case.measurement.evidence_adequacy {
        EvidenceAdequacyV1::Underpowered => {
            return (DispositionV1::NotEstimable, ReasonCodeV1::EvidenceUnderpowered);
        }
        EvidenceAdequacyV1::OutOfDomain => {
            return (DispositionV1::NotEstimable, ReasonCodeV1::EvidenceOutOfDomain);
        }
        EvidenceAdequacyV1::NotEstimable => {
            return (DispositionV1::NotEstimable, ReasonCodeV1::EvidenceNotEstimable);
        }
        EvidenceAdequacyV1::Invalid => {
            return (DispositionV1::Invalid, ReasonCodeV1::EvidenceInvalid);
        }
        EvidenceAdequacyV1::Sufficient => {}
    }

    if case.expected_effect == ExpectedEffectV1::NotEstimable {
        return (DispositionV1::NotEstimable, ReasonCodeV1::DeclaredNotEstimable);
    }

    let low = case.measurement.confidence_interval_low.expect("validated interval");
    let high = case.measurement.confidence_interval_high.expect("validated interval");
    match case.expected_effect {
        ExpectedEffectV1::Invariant => {
            let margin = case.decision_rule.equivalence_margin.expect("validated margin");
            if low >= -margin && high <= margin {
                (DispositionV1::Supported, ReasonCodeV1::IntervalWithinEquivalenceBounds)
            } else if low > margin || high < -margin {
                (DispositionV1::Contradicted, ReasonCodeV1::IntervalOutsideEquivalenceBounds)
            } else {
                (DispositionV1::Ambiguous, ReasonCodeV1::IntervalCrossesEquivalenceBoundary)
            }
        }
        ExpectedEffectV1::NonInvariant => {
            let margin = case.decision_rule.equivalence_margin.expect("validated margin");
            if low > margin || high < -margin {
                (DispositionV1::Supported, ReasonCodeV1::IntervalOutsideEquivalenceBounds)
            } else if low >= -margin && high <= margin {
                (DispositionV1::Contradicted, ReasonCodeV1::IntervalWithinEquivalenceBounds)
            } else {
                (DispositionV1::Ambiguous, ReasonCodeV1::IntervalCrossesEquivalenceBoundary)
            }
        }
        ExpectedEffectV1::Equivariant => {
            let expected = case.decision_rule.expected_delta.expect("validated expected delta");
            let tolerance = case.decision_rule.equivariance_tolerance.expect("validated tolerance");
            let residual_low = low - expected;
            let residual_high = high - expected;
            if residual_low >= -tolerance && residual_high <= tolerance {
                (DispositionV1::Supported, ReasonCodeV1::IntervalMatchesEquivarianceMap)
            } else if residual_low > tolerance || residual_high < -tolerance {
                (DispositionV1::Contradicted, ReasonCodeV1::IntervalContradictsEquivarianceMap)
            } else {
                (DispositionV1::Ambiguous, ReasonCodeV1::IntervalCrossesEquivarianceTolerance)
            }
        }
        ExpectedEffectV1::NotEstimable => {
            (DispositionV1::NotEstimable, ReasonCodeV1::DeclaredNotEstimable)
        }
    }
}

pub fn evaluate(case: &PropertyEffectCaseV1) -> Result<EvaluationReportV1, EvaluationError> {
    validate_case(case)?;
    let (disposition, reason) = assess(case);
    let payload = AssessmentPayloadV1 {
        schema_version: REPORT_SCHEMA.to_owned(),
        case_id: case.case_id.clone(),
        property_id: case.property_id.clone(),
        expected_effect: case.expected_effect,
        disposition,
        reason,
        canonical_query_sha256: case.canonical_query_sha256.clone(),
        intervention_manifest_sha256: case.intervention.manifest_sha256.clone(),
        intervention_execution_receipt_sha256: case.intervention.execution_receipt_sha256.clone(),
        intervention_validation_report_sha256: case.intervention.validation_report_sha256.clone(),
        source_window_receipt_sha256: case.source_window.window_receipt_sha256.clone(),
        output_window_receipt_sha256: case.output_window.window_receipt_sha256.clone(),
        source_window_support: (case.source_window.start_sample, case.source_window.end_sample),
        source_window_sample_rate_hz: case.source_window.sample_rate_hz,
        source_window_channel_count: case.source_window.channel_count,
        output_window_support: (case.output_window.start_sample, case.output_window.end_sample),
        output_window_sample_rate_hz: case.output_window.sample_rate_hz,
        output_window_channel_count: case.output_window.channel_count,
        preregistration_protocol_sha256: case.decision_rule.preregistration_protocol_sha256.clone(),
        margin_authority_sha256: case.decision_rule.margin_authority_sha256.clone(),
        measurement_method_id: case.measurement.method_id.clone(),
        measurement_configuration_sha256: case.measurement.configuration_sha256.clone(),
        uncertainty_method_sha256: case.measurement.uncertainty_method_sha256.clone(),
        dependence_design_sha256: case.measurement.dependence_design_sha256.clone(),
        selection_protocol_sha256: case.measurement.selection_protocol_sha256.clone(),
        required_confidence_level: case.decision_rule.required_confidence_level,
        measurement_acquired_at_unix_ms: case.measurement.acquired_at_unix_ms,
        evidence_adequacy: case.measurement.evidence_adequacy,
        is_preregistered_primary: case.measurement.is_preregistered_primary,
        observation_count: case.measurement.observation_count,
        effective_sample_size: case.measurement.effective_sample_size,
        independent_work_count: case.measurement.independent_work_count,
        independent_performer_session_count: case.measurement.independent_performer_session_count,
        source_estimate: case.measurement.source_estimate,
        output_estimate: case.measurement.output_estimate,
        observed_delta: case.measurement.paired_delta_estimate,
        confidence_interval_low: case.measurement.confidence_interval_low,
        confidence_interval_high: case.measurement.confidence_interval_high,
        confidence_level: case.measurement.confidence_level,
        equivalence_margin: case.decision_rule.equivalence_margin,
        expected_delta: case.decision_rule.expected_delta,
        equivariance_tolerance: case.decision_rule.equivariance_tolerance,
        unit: case.unit.clone(),
        method_sha256: case.measurement.method_sha256.clone(),
        calibration_sha256: case.measurement.calibration_sha256.clone(),
        source_audio_sha256: case.intervention.source_audio_sha256.clone(),
        output_audio_sha256: case.intervention.output_audio_sha256.clone(),
        claim_boundary: "Disposition applies only to this bound property, materialized artifacts, evidence windows, method/calibration domain, preregistered decision rule and supplied confidence interval. It is not universal musical equivalence or aesthetic judgment.".to_owned(),
    };
    let serialized = serde_json::to_vec(&payload).map_err(|_| EvaluationError::JsonSerialization)?;
    let report_sha256 = format!("{:x}", Sha256::digest(serialized));
    Ok(EvaluationReportV1 {
        assessment: payload,
        report_sha256,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> PropertyEffectCaseV1 {
        serde_json::from_str(include_str!(
            "../../../benchmarks/mel/fixtures/mel-hear-022-pulse-rate-stay-v0-1.json"
        )).expect("known-answer case fixture must parse")
    }

    fn set_interval(case: &mut PropertyEffectCaseV1, low: f64, high: f64) {
        case.measurement.confidence_interval_low = Some(low);
        case.measurement.confidence_interval_high = Some(high);
    }

    #[test]
    fn invariant_requires_entire_interval_inside_margin() {
        let report = evaluate(&base()).unwrap();
        assert_eq!(report.assessment.disposition, DispositionV1::Supported);
        assert_eq!(report.assessment.reason, ReasonCodeV1::IntervalWithinEquivalenceBounds);
    }

    #[test]
    fn invariant_interval_entirely_outside_margin_is_contradicted() {
        let mut case = base();
        set_interval(&mut case, 0.15, 0.24);
        assert_eq!(evaluate(&case).unwrap().assessment.disposition, DispositionV1::Contradicted);
    }

    #[test]
    fn invariant_wide_interval_is_ambiguous_not_a_false_same() {
        let mut case = base();
        set_interval(&mut case, -0.40, 0.42);
        let report = evaluate(&case).unwrap();
        assert_eq!(report.assessment.disposition, DispositionV1::Ambiguous);
    }

    #[test]
    fn non_invariant_requires_effect_beyond_sesoi() {
        let mut case = base();
        case.expected_effect = ExpectedEffectV1::NonInvariant;
        case.intervention.declared_effect = ExpectedEffectV1::NonInvariant;
        set_interval(&mut case, 0.14, 0.23);
        assert_eq!(evaluate(&case).unwrap().assessment.disposition, DispositionV1::Supported);
    }

    #[test]
    fn non_invariant_equivalent_interval_is_contradicted() {
        let mut case = base();
        case.expected_effect = ExpectedEffectV1::NonInvariant;
        case.intervention.declared_effect = ExpectedEffectV1::NonInvariant;
        assert_eq!(evaluate(&case).unwrap().assessment.disposition, DispositionV1::Contradicted);
    }

    #[test]
    fn non_invariant_interval_crossing_margin_is_ambiguous() {
        let mut case = base();
        case.expected_effect = ExpectedEffectV1::NonInvariant;
        case.intervention.declared_effect = ExpectedEffectV1::NonInvariant;
        set_interval(&mut case, 0.08, 0.14);
        assert_eq!(evaluate(&case).unwrap().assessment.disposition, DispositionV1::Ambiguous);
    }

    #[test]
    fn equivariant_interval_must_match_expected_property_map() {
        let mut case = base();
        case.expected_effect = ExpectedEffectV1::Equivariant;
        case.intervention.declared_effect = ExpectedEffectV1::Equivariant;
        case.decision_rule.equivalence_margin = None;
        case.decision_rule.expected_delta = Some(2.0);
        case.decision_rule.equivariance_tolerance = Some(0.1);
        set_interval(&mut case, 1.95, 2.05);
        let report = evaluate(&case).unwrap();
        assert_eq!(report.assessment.disposition, DispositionV1::Supported);
    }

    #[test]
    fn equivariant_interval_outside_map_is_contradicted() {
        let mut case = base();
        case.expected_effect = ExpectedEffectV1::Equivariant;
        case.intervention.declared_effect = ExpectedEffectV1::Equivariant;
        case.decision_rule.equivalence_margin = None;
        case.decision_rule.expected_delta = Some(2.0);
        case.decision_rule.equivariance_tolerance = Some(0.1);
        set_interval(&mut case, 2.2, 2.4);
        assert_eq!(evaluate(&case).unwrap().assessment.disposition, DispositionV1::Contradicted);
    }

    #[test]
    fn underpowered_evidence_is_not_estimable() {
        let mut case = base();
        case.measurement.evidence_adequacy = EvidenceAdequacyV1::Underpowered;
        case.measurement.source_estimate = None;
        case.measurement.output_estimate = None;
        case.measurement.paired_delta_estimate = None;
        case.measurement.confidence_interval_low = None;
        case.measurement.confidence_interval_high = None;
        case.measurement.confidence_level = None;
        case.measurement.effective_sample_size = None;
        assert_eq!(evaluate(&case).unwrap().assessment.disposition, DispositionV1::NotEstimable);
    }

    #[test]
    fn out_of_domain_evidence_is_not_estimable() {
        let mut case = base();
        case.measurement.evidence_adequacy = EvidenceAdequacyV1::OutOfDomain;
        assert_eq!(evaluate(&case).unwrap().assessment.disposition, DispositionV1::NotEstimable);
    }

    #[test]
    fn margin_registered_after_acquisition_is_rejected() {
        let mut case = base();
        case.decision_rule.registered_at_unix_ms = case.measurement.acquired_at_unix_ms + 1;
        assert_eq!(evaluate(&case).unwrap_err(), EvaluationError::RegistrationAfterAcquisition);
    }

    #[test]
    fn wrong_output_artifact_binding_is_rejected() {
        let mut case = base();
        case.intervention.output_audio_sha256 =
            "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff".to_owned();
        assert_eq!(evaluate(&case).unwrap_err(), EvaluationError::BindingMismatch("output audio/window"));
    }

    #[test]
    fn property_substitution_against_intervention_manifest_is_rejected() {
        let mut case = base();
        case.intervention.target_property_id = "chord_quality".to_owned();
        assert_eq!(
            evaluate(&case).unwrap_err(),
            EvaluationError::BindingMismatch("intervention.target_property_id")
        );
    }

    #[test]
    fn changed_query_or_measurement_property_is_rejected() {
        let mut case = base();
        case.measurement.property_id = "root_pitch_class".to_owned();
        assert_eq!(evaluate(&case).unwrap_err(), EvaluationError::BindingMismatch("measurement property or units"));
    }

    #[test]
    fn non_invariant_interval_touching_margin_is_ambiguous() {
        let mut case = base();
        case.expected_effect = ExpectedEffectV1::NonInvariant;
        case.intervention.declared_effect = ExpectedEffectV1::NonInvariant;
        set_interval(&mut case, 0.10, 0.20);
        assert_eq!(evaluate(&case).unwrap().assessment.disposition, DispositionV1::Ambiguous);
    }

    #[test]
    fn invariant_interval_at_both_inclusive_bounds_is_supported() {
        let mut case = base();
        set_interval(&mut case, -0.10, 0.10);
        assert_eq!(evaluate(&case).unwrap().assessment.disposition, DispositionV1::Supported);
    }

    #[test]
    fn wrong_window_receipt_is_rejected() {
        let mut case = base();
        case.measurement.output_window_receipt_sha256 =
            "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff".to_owned();
        assert_eq!(
            evaluate(&case).unwrap_err(),
            EvaluationError::BindingMismatch("measurement output window receipt")
        );
    }

    #[test]
    fn non_primary_analysis_cannot_determine_primary_disposition() {
        let mut case = base();
        case.measurement.is_preregistered_primary = false;
        assert_eq!(evaluate(&case).unwrap_err(), EvaluationError::InvalidDecisionRule);
    }

    #[test]
    fn confidence_level_must_match_preregistered_level() {
        let mut case = base();
        case.measurement.confidence_level = Some(0.95);
        assert_eq!(evaluate(&case).unwrap_err(), EvaluationError::InvalidStatisticalSummary);
    }

    #[test]
    fn confidence_interval_must_contain_paired_estimate() {
        let mut case = base();
        set_interval(&mut case, 0.1, 0.2);
        assert_eq!(evaluate(&case).unwrap_err(), EvaluationError::InvalidStatisticalSummary);
    }

    #[test]
    fn source_output_delta_must_be_consistent() {
        let mut case = base();
        case.measurement.paired_delta_estimate = Some(0.5);
        assert_eq!(evaluate(&case).unwrap_err(), EvaluationError::InvalidStatisticalSummary);
    }

    #[test]
    fn deterministic_report_digest_is_stable() {
        let case = base();
        let first = evaluate(&case).unwrap();
        let second = evaluate(&case).unwrap();
        assert_eq!(first.report_sha256, second.report_sha256);
        assert_eq!(first, second);
    }

    #[test]
    fn unknown_fields_reject_during_deserialization() {
        let mut value: serde_json::Value = serde_json::from_str(include_str!(
            "../../../benchmarks/mel/fixtures/mel-hear-022-chord-quality-stay-v0-1.json"
        )).unwrap();
        value["hidden_reference_leak"] = serde_json::Value::Bool(true);
        assert!(serde_json::from_value::<PropertyEffectCaseV1>(value).is_err());
    }
}
