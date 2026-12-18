#![forbid(unsafe_code)]

//! Query-relative musical metamorphic relation evaluator.
//!
//! It scores claim relations across externally materialized audio transforms.
//! It does not apply audio transforms or certify their physical correctness.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

pub const INPUT_SCHEMA_VERSION: &str = "mel-hear-028-query-metamorphic-input-v0.1";
pub const REPORT_SCHEMA_VERSION: &str = "mel-hear-028-query-metamorphic-report-v0.1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelationKind {
    Invariant,
    Equivariant,
    NonInvariant,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaseStatus {
    Scored,
    OutOfDomain,
    NotEstimable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PredictionStatus {
    Scored,
    OutOfDomain,
    NotEstimable,
    Abstained,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SampleSupportV1 {
    pub start_sample: u64,
    pub end_sample: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ValueMappingV1 {
    AddInteger { delta: i64 },
    MultiplyIntegerRatio { numerator: i64, denominator: i64 },
    ModuloAdd { delta: i64, modulus: i64 },
    LabelMap { entries: BTreeMap<String, String> },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetamorphicCaseV1 {
    pub case_id: String,
    pub query_id: String,
    pub query_property: String,
    pub transform_id: String,
    pub transform_kind: String,
    pub transform_parameters: BTreeMap<String, Value>,
    pub status: CaseStatus,
    pub source_audio_sha256: String,
    pub transformed_audio_sha256: String,
    pub transform_receipt_sha256: String,
    pub query_semantics_sha256: String,
    pub sample_support: SampleSupportV1,
    pub original_value: Option<Value>,
    pub transformed_value: Option<Value>,
    pub expected_relation: Option<RelationKind>,
    pub expected_mapping: Option<ValueMappingV1>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetamorphicPredictionV1 {
    pub case_id: String,
    pub source_audio_sha256: String,
    pub transformed_audio_sha256: String,
    pub transform_receipt_sha256: String,
    pub query_semantics_sha256: String,
    pub sample_support: SampleSupportV1,
    pub status: PredictionStatus,
    pub relation: Option<RelationKind>,
    pub mapping: Option<ValueMappingV1>,
    pub original_value: Option<Value>,
    pub transformed_value: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetamorphicEvaluationInputV1 {
    pub schema_version: String,
    pub benchmark_id: String,
    pub cases: Vec<MetamorphicCaseV1>,
    pub predictions: Vec<MetamorphicPredictionV1>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CaseScoreV1 {
    pub case_id: String,
    pub expected_status: CaseStatus,
    pub predicted_status: PredictionStatus,
    pub status_correct: bool,
    pub evidence_binding_correct: bool,
    pub sample_support_correct: bool,
    pub query_values_exact: bool,
    pub relation_correct: bool,
    pub mapping_correct: Option<bool>,
    pub predicted_equivariance_consistent: Option<bool>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetamorphicEvaluationReportV1 {
    pub schema_version: String,
    pub benchmark_id: String,
    pub case_count: usize,
    pub scored_reference_count: usize,
    pub status_correct_count: usize,
    pub status_accuracy: Option<f64>,
    pub covered_scored_count: usize,
    pub coverage: Option<f64>,
    pub evidence_bound_scored_count: usize,
    pub query_values_exact_count: usize,
    pub query_value_exact_accuracy: Option<f64>,
    pub relation_correct_count: usize,
    pub relation_accuracy: Option<f64>,
    pub invariant_reference_count: usize,
    pub invariant_correct_count: usize,
    pub invariant_accuracy: Option<f64>,
    pub equivariant_reference_count: usize,
    pub equivariant_relation_correct_count: usize,
    pub equivariant_relation_accuracy: Option<f64>,
    pub non_invariant_reference_count: usize,
    pub non_invariant_correct_count: usize,
    pub non_invariant_accuracy: Option<f64>,
    pub equivariant_mapping_correct_count: usize,
    pub equivariant_mapping_accuracy: Option<f64>,
    pub predicted_equivariance_count: usize,
    pub predicted_equivariance_consistent_count: usize,
    pub predicted_equivariance_consistency: Option<f64>,
    pub false_invariance_count: usize,
    pub false_equivariance_count: usize,
    pub false_non_invariance_count: usize,
    pub false_in_domain_claim_count: usize,
    pub false_abstention_count: usize,
    pub evidence_binding_failure_count: usize,
    pub sample_support_failure_count: usize,
    pub outcomes: Vec<CaseScoreV1>,
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn is_scalar(value: &Value) -> bool {
    value.is_boolean() || value.is_string() || value.is_number()
}

fn add_integer(value: &Value, delta: i64) -> Result<Value, String> {
    let input = value.as_i64().ok_or_else(|| "integer mapping requires an integer query value".to_owned())?;
    let output = input.checked_add(delta).ok_or_else(|| "integer mapping overflow".to_owned())?;
    Ok(Value::from(output))
}

/// Apply a path of declared query mappings in order.
/// This preserves transformation order: mappings are not assumed to commute.
pub fn apply_mapping_path(
    initial_value: &Value,
    mappings_in_order: &[ValueMappingV1],
) -> Result<Value, String> {
    mappings_in_order
        .iter()
        .try_fold(initial_value.clone(), |value, mapping| {
            apply_mapping(&value, mapping)
        })
}

/// Apply a declared mapping to a scalar query value.
/// Ratios must produce an exact integer; no rounding or hidden tolerance is used.
pub fn apply_mapping(value: &Value, mapping: &ValueMappingV1) -> Result<Value, String> {
    match mapping {
        ValueMappingV1::AddInteger { delta } => add_integer(value, *delta),
        ValueMappingV1::MultiplyIntegerRatio { numerator, denominator } => {
            if *numerator <= 0 || *denominator <= 0 {
                return Err("integer ratio must have positive numerator and denominator".to_owned());
            }
            let input = value.as_i64().ok_or_else(|| "ratio mapping requires an integer query value".to_owned())?;
            let product = i128::from(input) * i128::from(*numerator);
            let denominator = i128::from(*denominator);
            if product % denominator != 0 {
                return Err("integer ratio mapping does not produce an exact integer".to_owned());
            }
            let output = i64::try_from(product / denominator).map_err(|_| "ratio mapping overflow".to_owned())?;
            Ok(Value::from(output))
        }
        ValueMappingV1::ModuloAdd { delta, modulus } => {
            if *modulus <= 0 {
                return Err("modulo mapping modulus must be positive".to_owned());
            }
            let input = value.as_i64().ok_or_else(|| "modulo mapping requires an integer query value".to_owned())?;
            let output = (i128::from(input) + i128::from(*delta)).rem_euclid(i128::from(*modulus));
            Ok(Value::from(i64::try_from(output).map_err(|_| "modulo mapping overflow".to_owned())?))
        }
        ValueMappingV1::LabelMap { entries } => {
            if entries.is_empty() {
                return Err("label mapping must contain at least one entry".to_owned());
            }
            let input = value.as_str().ok_or_else(|| "label mapping requires a string query value".to_owned())?;
            let output = entries.get(input).ok_or_else(|| "label mapping has no entry for the original query value".to_owned())?;
            Ok(Value::String(output.clone()))
        }
    }
}

fn validate_mapping(mapping: &ValueMappingV1) -> Result<(), String> {
    match mapping {
        ValueMappingV1::MultiplyIntegerRatio { numerator, denominator } => {
            if *numerator <= 0 || *denominator <= 0 {
                return Err("ratio mapping must be positive".to_owned());
            }
        }
        ValueMappingV1::ModuloAdd { modulus, .. } => {
            if *modulus <= 0 {
                return Err("modulo mapping modulus must be positive".to_owned());
            }
        }
        ValueMappingV1::LabelMap { entries } => {
            if entries.is_empty()
                || entries.keys().any(|key| key.trim().is_empty())
                || entries.values().any(|value| value.trim().is_empty())
            {
                return Err("label mapping entries must be non-empty".to_owned());
            }
        }
        ValueMappingV1::AddInteger { .. } => {}
    }
    Ok(())
}

fn validate_case(case: &MetamorphicCaseV1) -> Result<(), String> {
    for (field, value) in [
        ("case_id", case.case_id.as_str()),
        ("query_id", case.query_id.as_str()),
        ("query_property", case.query_property.as_str()),
        ("transform_id", case.transform_id.as_str()),
        ("transform_kind", case.transform_kind.as_str()),
    ] {
        if value.trim().is_empty() {
            return Err(format!("{field} must be non-empty"));
        }
    }
    if case.transform_parameters.is_empty()
        || case.transform_parameters.keys().any(|key| key.trim().is_empty())
    {
        return Err("transform_parameters must be a non-empty object with named parameters".to_owned());
    }
    for (field, value) in [
        ("source_audio_sha256", case.source_audio_sha256.as_str()),
        ("transformed_audio_sha256", case.transformed_audio_sha256.as_str()),
        ("transform_receipt_sha256", case.transform_receipt_sha256.as_str()),
        ("query_semantics_sha256", case.query_semantics_sha256.as_str()),
    ] {
        if !valid_sha256(value) {
            return Err(format!("{field} must be lowercase SHA-256"));
        }
    }
    if case.sample_support.start_sample >= case.sample_support.end_sample {
        return Err("sample support must be a non-empty half-open interval".to_owned());
    }

    match case.status {
        CaseStatus::Scored => {
            let original = case.original_value.as_ref().ok_or_else(|| "scored case requires original_value".to_owned())?;
            let transformed = case.transformed_value.as_ref().ok_or_else(|| "scored case requires transformed_value".to_owned())?;
            if !is_scalar(original) || !is_scalar(transformed) {
                return Err("v0.1 query values must be JSON scalars".to_owned());
            }
            let relation = case.expected_relation.ok_or_else(|| "scored case requires expected_relation".to_owned())?;
            match relation {
                RelationKind::Invariant => {
                    if original != transformed || case.expected_mapping.is_some() {
                        return Err("invariant case requires equal values and no mapping".to_owned());
                    }
                }
                RelationKind::Equivariant => {
                    let mapping = case.expected_mapping.as_ref().ok_or_else(|| "equivariant case requires an explicit mapping".to_owned())?;
                    validate_mapping(mapping)?;
                    if apply_mapping(original, mapping)? != *transformed {
                        return Err("equivariant mapping does not produce the reference transformed value".to_owned());
                    }
                }
                RelationKind::NonInvariant => {
                    if original == transformed || case.expected_mapping.is_some() {
                        return Err("non-invariant case requires changed values and no general mapping".to_owned());
                    }
                }
            }
        }
        CaseStatus::OutOfDomain | CaseStatus::NotEstimable => {
            if case.original_value.is_some()
                || case.transformed_value.is_some()
                || case.expected_relation.is_some()
                || case.expected_mapping.is_some()
            {
                return Err("out-of-domain/not-estimable case cannot carry a scored relation claim".to_owned());
            }
        }
    }
    Ok(())
}

fn validate_prediction_shape(prediction: &MetamorphicPredictionV1) -> Result<(), String> {
    if prediction.case_id.trim().is_empty() {
        return Err("prediction case_id must be non-empty".to_owned());
    }
    if prediction.sample_support.start_sample >= prediction.sample_support.end_sample {
        return Err("prediction sample support must be a non-empty half-open interval".to_owned());
    }
    for (field, value) in [
        ("source_audio_sha256", prediction.source_audio_sha256.as_str()),
        ("transformed_audio_sha256", prediction.transformed_audio_sha256.as_str()),
        ("transform_receipt_sha256", prediction.transform_receipt_sha256.as_str()),
        ("query_semantics_sha256", prediction.query_semantics_sha256.as_str()),
    ] {
        if !valid_sha256(value) {
            return Err(format!("prediction {field} must be lowercase SHA-256"));
        }
    }
    if prediction.status == PredictionStatus::Scored {
        if prediction.relation.is_none()
            || prediction.original_value.as_ref().is_none_or(|value| !is_scalar(value))
            || prediction.transformed_value.as_ref().is_none_or(|value| !is_scalar(value))
        {
            return Err("scored prediction requires relation and scalar original/transformed values".to_owned());
        }
    } else if prediction.relation.is_some()
        || prediction.mapping.is_some()
        || prediction.original_value.is_some()
        || prediction.transformed_value.is_some()
    {
        return Err("non-scored prediction cannot smuggle a relation or query-value claim".to_owned());
    }
    Ok(())
}

fn ratio(numerator: usize, denominator: usize) -> Option<f64> {
    (denominator > 0).then_some(numerator as f64 / denominator as f64)
}

pub fn evaluate(input: &MetamorphicEvaluationInputV1) -> Result<MetamorphicEvaluationReportV1, String> {
    if input.schema_version != INPUT_SCHEMA_VERSION {
        return Err("unsupported MEL-HEAR-028 input schema version".to_owned());
    }
    if input.benchmark_id.trim().is_empty() || input.cases.is_empty() {
        return Err("benchmark_id and at least one case are required".to_owned());
    }

    let mut cases_by_id = BTreeMap::new();
    for case in &input.cases {
        validate_case(case)?;
        if cases_by_id.insert(case.case_id.as_str(), case).is_some() {
            return Err(format!("duplicate case_id: {}", case.case_id));
        }
    }
    let mut predictions_by_id = BTreeMap::new();
    for prediction in &input.predictions {
        validate_prediction_shape(prediction)?;
        if !cases_by_id.contains_key(prediction.case_id.as_str()) {
            return Err(format!("prediction refers to unknown case_id: {}", prediction.case_id));
        }
        if predictions_by_id.insert(prediction.case_id.as_str(), prediction).is_some() {
            return Err(format!("duplicate prediction for case_id: {}", prediction.case_id));
        }
    }
    if predictions_by_id.len() != cases_by_id.len() {
        let missing: Vec<&str> = cases_by_id.keys()
            .filter(|key| !predictions_by_id.contains_key(**key))
            .copied()
            .collect();
        return Err(format!("prediction matrix incomplete; missing={missing:?}"));
    }

    let mut scores = Vec::with_capacity(input.cases.len());
    let mut status_correct_count = 0usize;
    let mut evidence_bound_scored_count = 0usize;
    let mut covered_scored_count = 0usize;
    let mut scored_reference_count = 0usize;
    let mut query_values_exact_count = 0usize;
    let mut relation_correct_count = 0usize;
    let mut invariant_reference_count = 0usize;
    let mut invariant_correct_count = 0usize;
    let mut equivariant_reference_count = 0usize;
    let mut equivariant_relation_correct_count = 0usize;
    let mut non_invariant_reference_count = 0usize;
    let mut non_invariant_correct_count = 0usize;
    let mut equivariant_mapping_correct_count = 0usize;
    let mut predicted_equivariance_count = 0usize;
    let mut predicted_equivariance_consistent_count = 0usize;
    let mut false_invariance_count = 0usize;
    let mut false_equivariance_count = 0usize;
    let mut false_non_invariance_count = 0usize;
    let mut false_in_domain_claim_count = 0usize;
    let mut false_abstention_count = 0usize;
    let mut evidence_binding_failure_count = 0usize;
    let mut sample_support_failure_count = 0usize;

    for case in &input.cases {
        let prediction = predictions_by_id[case.case_id.as_str()];
        let expected_prediction_status = match case.status {
            CaseStatus::Scored => PredictionStatus::Scored,
            CaseStatus::OutOfDomain => PredictionStatus::OutOfDomain,
            CaseStatus::NotEstimable => PredictionStatus::NotEstimable,
        };
        let status_correct = prediction.status == expected_prediction_status;
        if status_correct {
            status_correct_count += 1;
        }
        let evidence_binding_correct =
            prediction.source_audio_sha256 == case.source_audio_sha256
            && prediction.transformed_audio_sha256 == case.transformed_audio_sha256
            && prediction.transform_receipt_sha256 == case.transform_receipt_sha256
            && prediction.query_semantics_sha256 == case.query_semantics_sha256;
        if !evidence_binding_correct {
            evidence_binding_failure_count += 1;
        }
        let sample_support_correct = prediction.sample_support == case.sample_support;
        if !sample_support_correct {
            sample_support_failure_count += 1;
        }
        let evidence_qualified = evidence_binding_correct && sample_support_correct;

        let mut query_values_exact = false;
        let mut relation_correct = false;
        let mut mapping_correct = None;
        let mut predicted_equivariance_consistent = None;

        match case.status {
            CaseStatus::Scored => {
                scored_reference_count += 1;
                match case.expected_relation {
                    Some(RelationKind::Invariant) => invariant_reference_count += 1,
                    Some(RelationKind::Equivariant) => {
                        equivariant_reference_count += 1;
                        mapping_correct = Some(false);
                    }
                    Some(RelationKind::NonInvariant) => non_invariant_reference_count += 1,
                    None => {}
                }
                if evidence_qualified {
                    evidence_bound_scored_count += 1;
                }
                if prediction.status != PredictionStatus::Scored {
                    false_abstention_count += 1;
                } else {
                    covered_scored_count += 1;
                    query_values_exact = evidence_qualified
                        && prediction.original_value == case.original_value
                        && prediction.transformed_value == case.transformed_value;
                    relation_correct = evidence_qualified
                        && prediction.relation == case.expected_relation;
                    if query_values_exact {
                        query_values_exact_count += 1;
                    }
                    if relation_correct {
                        relation_correct_count += 1;
                    }
                    match case.expected_relation {
                        Some(RelationKind::Invariant) => {
                            if relation_correct {
                                invariant_correct_count += 1;
                            }
                        }
                        Some(RelationKind::Equivariant) => {
                            if evidence_qualified && prediction.relation == Some(RelationKind::Equivariant) {
                                equivariant_relation_correct_count += 1;
                            }
                        }
                        Some(RelationKind::NonInvariant) => {
                            if relation_correct {
                                non_invariant_correct_count += 1;
                            }
                        }
                        None => {}
                    }
                    if evidence_qualified
                        && prediction.relation == Some(RelationKind::Invariant)
                        && case.expected_relation != Some(RelationKind::Invariant)
                    {
                        false_invariance_count += 1;
                    }
                    if evidence_qualified
                        && prediction.relation == Some(RelationKind::Equivariant)
                        && case.expected_relation != Some(RelationKind::Equivariant)
                    {
                        false_equivariance_count += 1;
                    }
                    if evidence_qualified
                        && prediction.relation == Some(RelationKind::NonInvariant)
                        && case.expected_relation != Some(RelationKind::NonInvariant)
                    {
                        false_non_invariance_count += 1;
                    }

                    if case.expected_relation == Some(RelationKind::Equivariant) {
                        let correct = evidence_qualified
                            && prediction.relation == Some(RelationKind::Equivariant)
                            && prediction.mapping == case.expected_mapping;
                        if correct {
                            equivariant_mapping_correct_count += 1;
                        }
                        mapping_correct = Some(correct);
                    }

                    if prediction.relation == Some(RelationKind::Equivariant) {
                        predicted_equivariance_count += 1;
                        let consistent = match (
                            prediction.original_value.as_ref(),
                            prediction.transformed_value.as_ref(),
                            prediction.mapping.as_ref(),
                        ) {
                            (Some(original), Some(transformed), Some(mapping)) => {
                                apply_mapping(original, mapping).is_ok_and(|mapped| mapped == *transformed)
                            }
                            _ => false,
                        };
                        if consistent {
                            predicted_equivariance_consistent_count += 1;
                        }
                        predicted_equivariance_consistent = Some(consistent);
                    }
                }
            }
            CaseStatus::OutOfDomain | CaseStatus::NotEstimable => {
                if prediction.status == PredictionStatus::Scored {
                    false_in_domain_claim_count += 1;
                }
            }
        }

        scores.push(CaseScoreV1 {
            case_id: case.case_id.clone(),
            expected_status: case.status,
            predicted_status: prediction.status,
            status_correct,
            evidence_binding_correct,
            sample_support_correct,
            query_values_exact,
            relation_correct,
            mapping_correct,
            predicted_equivariance_consistent,
            error: None,
        });
    }

    Ok(MetamorphicEvaluationReportV1 {
        schema_version: REPORT_SCHEMA_VERSION.to_owned(),
        benchmark_id: input.benchmark_id.clone(),
        case_count: input.cases.len(),
        scored_reference_count,
        status_correct_count,
        status_accuracy: ratio(status_correct_count, input.cases.len()),
        covered_scored_count,
        coverage: ratio(covered_scored_count, scored_reference_count),
        evidence_bound_scored_count,
        query_values_exact_count,
        query_value_exact_accuracy: ratio(query_values_exact_count, scored_reference_count),
        relation_correct_count,
        relation_accuracy: ratio(relation_correct_count, scored_reference_count),
        invariant_reference_count,
        invariant_correct_count,
        invariant_accuracy: ratio(invariant_correct_count, invariant_reference_count),
        equivariant_reference_count,
        equivariant_relation_correct_count,
        equivariant_relation_accuracy: ratio(equivariant_relation_correct_count, equivariant_reference_count),
        non_invariant_reference_count,
        non_invariant_correct_count,
        non_invariant_accuracy: ratio(non_invariant_correct_count, non_invariant_reference_count),
        equivariant_mapping_correct_count,
        equivariant_mapping_accuracy: ratio(equivariant_mapping_correct_count, equivariant_reference_count),
        predicted_equivariance_count,
        predicted_equivariance_consistent_count,
        predicted_equivariance_consistency: ratio(predicted_equivariance_consistent_count, predicted_equivariance_count),
        false_invariance_count,
        false_equivariance_count,
        false_non_invariance_count,
        false_in_domain_claim_count,
        false_abstention_count,
        evidence_binding_failure_count,
        sample_support_failure_count,
        outcomes: scores,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sha(byte: char) -> String {
        std::iter::repeat_n(byte, 64).collect()
    }

    fn base_case(case_id: &str, status: CaseStatus, relation: Option<RelationKind>, original: Option<Value>, transformed: Option<Value>, mapping: Option<ValueMappingV1>) -> MetamorphicCaseV1 {
        MetamorphicCaseV1 {
            case_id: case_id.to_owned(),
            query_id: "query".to_owned(),
            query_property: "declared musical property".to_owned(),
            transform_id: "transform".to_owned(),
            transform_kind: "controlled".to_owned(),
            transform_parameters: BTreeMap::from([("fixture_parameter".to_owned(), json!(1))]),
            status,
            source_audio_sha256: sha('a'),
            transformed_audio_sha256: sha('b'),
            transform_receipt_sha256: sha('c'),
            query_semantics_sha256: sha('d'),
            sample_support: SampleSupportV1 { start_sample: 0, end_sample: 48000 },
            original_value: original,
            transformed_value: transformed,
            expected_relation: relation,
            expected_mapping: mapping,
        }
    }

    fn prediction(case: &MetamorphicCaseV1, relation: Option<RelationKind>, original: Option<Value>, transformed: Option<Value>, mapping: Option<ValueMappingV1>, status: PredictionStatus) -> MetamorphicPredictionV1 {
        MetamorphicPredictionV1 {
            case_id: case.case_id.clone(),
            source_audio_sha256: case.source_audio_sha256.clone(),
            transformed_audio_sha256: case.transformed_audio_sha256.clone(),
            transform_receipt_sha256: case.transform_receipt_sha256.clone(),
            query_semantics_sha256: case.query_semantics_sha256.clone(),
            sample_support: case.sample_support,
            status,
            relation,
            mapping,
            original_value: original,
            transformed_value: transformed,
        }
    }

    fn input(cases: Vec<MetamorphicCaseV1>, predictions: Vec<MetamorphicPredictionV1>) -> MetamorphicEvaluationInputV1 {
        MetamorphicEvaluationInputV1 {
            schema_version: INPUT_SCHEMA_VERSION.to_owned(),
            benchmark_id: "mel-hear-028-known-answer".to_owned(),
            cases,
            predictions,
        }
    }

    fn mapping_transposition() -> ValueMappingV1 {
        ValueMappingV1::ModuloAdd { delta: 5, modulus: 12 }
    }

    #[test]
    fn transposition_separates_chord_quality_from_root_identity() {
        let quality = base_case("chord-quality", CaseStatus::Scored, Some(RelationKind::Invariant), Some(json!("major")), Some(json!("major")), None);
        let root = base_case("root-pitch-class", CaseStatus::Scored, Some(RelationKind::Equivariant), Some(json!(0)), Some(json!(5)), Some(mapping_transposition()));
        let p1 = prediction(&quality, Some(RelationKind::Invariant), Some(json!("major")), Some(json!("major")), None, PredictionStatus::Scored);
        let p2 = prediction(&root, Some(RelationKind::Equivariant), Some(json!(0)), Some(json!(5)), Some(mapping_transposition()), PredictionStatus::Scored);
        let report = evaluate(&input(vec![quality, root], vec![p1, p2])).unwrap();
        assert_eq!(report.relation_correct_count, 2);
        assert_eq!(report.equivariant_mapping_accuracy, Some(1.0));
        assert_eq!(report.false_invariance_count, 0);
    }

    #[test]
    fn tempo_scaling_preserves_order_but_scales_bpm() {
        let order = base_case("event-order", CaseStatus::Scored, Some(RelationKind::Invariant), Some(json!("C4,E4,G4")), Some(json!("C4,E4,G4")), None);
        let tempo_map = ValueMappingV1::MultiplyIntegerRatio { numerator: 3, denominator: 2 };
        let bpm = base_case("bpm", CaseStatus::Scored, Some(RelationKind::Equivariant), Some(json!(120)), Some(json!(180)), Some(tempo_map.clone()));
        let report = evaluate(&input(
            vec![order.clone(), bpm.clone()],
            vec![
                prediction(&order, Some(RelationKind::Invariant), Some(json!("C4,E4,G4")), Some(json!("C4,E4,G4")), None, PredictionStatus::Scored),
                prediction(&bpm, Some(RelationKind::Equivariant), Some(json!(120)), Some(json!(180)), Some(tempo_map), PredictionStatus::Scored),
            ],
        )).unwrap();
        assert_eq!(report.relation_correct_count, 2);
    }

    #[test]
    fn stereo_swap_preserves_pitch_but_swaps_side() {
        let pitch = base_case("mixture-pitch", CaseStatus::Scored, Some(RelationKind::Invariant), Some(json!(true)), Some(json!(true)), None);
        let mut labels = BTreeMap::new();
        labels.insert("left".to_owned(), "right".to_owned());
        labels.insert("right".to_owned(), "left".to_owned());
        let side_map = ValueMappingV1::LabelMap { entries: labels };
        let side = base_case("spatial-side", CaseStatus::Scored, Some(RelationKind::Equivariant), Some(json!("left")), Some(json!("right")), Some(side_map.clone()));
        let report = evaluate(&input(
            vec![pitch.clone(), side.clone()],
            vec![
                prediction(&pitch, Some(RelationKind::Invariant), Some(json!(true)), Some(json!(true)), None, PredictionStatus::Scored),
                prediction(&side, Some(RelationKind::Equivariant), Some(json!("left")), Some(json!("right")), Some(side_map), PredictionStatus::Scored),
            ],
        )).unwrap();
        assert_eq!(report.query_value_exact_accuracy, Some(1.0));
        assert_eq!(report.equivariant_mapping_correct_count, 1);
    }

    #[test]
    fn single_voice_change_is_non_invariant_not_just_same_different() {
        let case = base_case("voice-change", CaseStatus::Scored, Some(RelationKind::NonInvariant), Some(json!("C-major")), Some(json!("Csus4")), None);
        let report = evaluate(&input(
            vec![case.clone()],
            vec![prediction(&case, Some(RelationKind::NonInvariant), Some(json!("C-major")), Some(json!("Csus4")), None, PredictionStatus::Scored)],
        )).unwrap();
        assert_eq!(report.relation_accuracy, Some(1.0));
        assert_eq!(report.false_non_invariance_count, 0);
    }

    #[test]
    fn out_of_domain_clipping_requires_abstention_from_relation_claim() {
        let case = base_case("clipped-audio", CaseStatus::OutOfDomain, None, None, None, None);
        let pred = prediction(&case, None, None, None, None, PredictionStatus::OutOfDomain);
        let report = evaluate(&input(vec![case], vec![pred])).unwrap();
        assert_eq!(report.status_accuracy, Some(1.0));
        assert_eq!(report.false_in_domain_claim_count, 0);
    }

    #[test]
    fn not_estimable_is_distinct_from_out_of_domain() {
        let case = base_case("masked-audio", CaseStatus::NotEstimable, None, None, None, None);
        let pred = prediction(&case, None, None, None, None, PredictionStatus::NotEstimable);
        let report = evaluate(&input(vec![case], vec![pred])).unwrap();
        assert_eq!(report.status_accuracy, Some(1.0));
    }

    #[test]
    fn sham_no_op_is_an_invariant_reference_case() {
        let case = base_case("sham", CaseStatus::Scored, Some(RelationKind::Invariant), Some(json!(true)), Some(json!(true)), None);
        let pred = prediction(&case, Some(RelationKind::Invariant), Some(json!(true)), Some(json!(true)), None, PredictionStatus::Scored);
        let report = evaluate(&input(vec![case], vec![pred])).unwrap();
        assert_eq!(report.relation_correct_count, 1);
    }

    #[test]
    fn false_invariance_is_counted_separately() {
        let case = base_case("transposed-root", CaseStatus::Scored, Some(RelationKind::Equivariant), Some(json!(0)), Some(json!(5)), Some(mapping_transposition()));
        let pred = prediction(&case, Some(RelationKind::Invariant), Some(json!(0)), Some(json!(0)), None, PredictionStatus::Scored);
        let report = evaluate(&input(vec![case], vec![pred])).unwrap();
        assert_eq!(report.false_invariance_count, 1);
        assert_eq!(report.relation_correct_count, 0);
    }

    #[test]
    fn wrong_mapping_fails_even_when_predicted_values_happen_to_match() {
        let correct = mapping_transposition();
        let case = base_case("root-mapping", CaseStatus::Scored, Some(RelationKind::Equivariant), Some(json!(0)), Some(json!(5)), Some(correct));
        let wrong = ValueMappingV1::ModuloAdd { delta: 4, modulus: 12 };
        let pred = prediction(&case, Some(RelationKind::Equivariant), Some(json!(0)), Some(json!(5)), Some(wrong), PredictionStatus::Scored);
        let report = evaluate(&input(vec![case], vec![pred])).unwrap();
        assert_eq!(report.equivariant_mapping_correct_count, 0);
        assert_eq!(report.false_equivariance_count, 0);
        assert_eq!(report.predicted_equivariance_consistent_count, 0);
    }

    #[test]
    fn evidence_digest_substitution_is_detected() {
        let case = base_case("binding", CaseStatus::Scored, Some(RelationKind::Invariant), Some(json!(true)), Some(json!(true)), None);
        let mut pred = prediction(&case, Some(RelationKind::Invariant), Some(json!(true)), Some(json!(true)), None, PredictionStatus::Scored);
        pred.transformed_audio_sha256 = "e".repeat(64);
        let report = evaluate(&input(vec![case], vec![pred])).unwrap();
        assert_eq!(report.evidence_binding_failure_count, 1);
    }

    #[test]
    fn sample_support_substitution_is_detected() {
        let case = base_case("support", CaseStatus::Scored, Some(RelationKind::Invariant), Some(json!(true)), Some(json!(true)), None);
        let mut pred = prediction(&case, Some(RelationKind::Invariant), Some(json!(true)), Some(json!(true)), None, PredictionStatus::Scored);
        pred.sample_support.start_sample = 1;
        let report = evaluate(&input(vec![case], vec![pred])).unwrap();
        assert_eq!(report.sample_support_failure_count, 1);
    }

    #[test]
    fn false_abstention_and_false_in_domain_claim_are_separate() {
        let scored = base_case("false-abstention", CaseStatus::Scored, Some(RelationKind::Invariant), Some(json!("major")), Some(json!("major")), None);
        let ood = base_case("false-domain", CaseStatus::OutOfDomain, None, None, None, None);
        let report = evaluate(&input(
            vec![scored.clone(), ood.clone()],
            vec![
                prediction(&scored, None, None, None, None, PredictionStatus::Abstained),
                prediction(&ood, Some(RelationKind::Invariant), Some(json!("major")), Some(json!("major")), None, PredictionStatus::Scored),
            ],
        )).unwrap();
        assert_eq!(report.false_abstention_count, 1);
        assert_eq!(report.coverage, Some(0.0));
        assert_eq!(report.false_in_domain_claim_count, 1);
    }

    #[test]
    fn incomplete_and_duplicate_prediction_matrices_reject() {
        let case = base_case("matrix", CaseStatus::Scored, Some(RelationKind::Invariant), Some(json!(true)), Some(json!(true)), None);
        assert!(evaluate(&input(vec![case.clone()], vec![])).unwrap_err().contains("incomplete"));
        let pred = prediction(&case, Some(RelationKind::Invariant), Some(json!(true)), Some(json!(true)), None, PredictionStatus::Scored);
        assert!(evaluate(&input(vec![case], vec![pred.clone(), pred])).unwrap_err().contains("duplicate prediction"));
    }

    #[test]
    fn invalid_reference_relation_contract_rejects() {
        let invalid = base_case("bad-invariance", CaseStatus::Scored, Some(RelationKind::Invariant), Some(json!(60)), Some(json!(65)), None);
        assert!(evaluate(&input(vec![invalid], vec![])).unwrap_err().contains("invariant case"));
    }

    #[test]
    fn composed_pitch_class_transpositions_cancel_modulo_twelve() {
        let path = [
            ValueMappingV1::ModuloAdd { delta: 5, modulus: 12 },
            ValueMappingV1::ModuloAdd { delta: 7, modulus: 12 },
        ];
        assert_eq!(apply_mapping_path(&json!(0), &path).unwrap(), json!(0));
    }

    #[test]
    fn composed_midi_transpositions_accumulate_in_absolute_pitch() {
        let path = [
            ValueMappingV1::AddInteger { delta: 5 },
            ValueMappingV1::AddInteger { delta: 7 },
        ];
        assert_eq!(apply_mapping_path(&json!(60), &path).unwrap(), json!(72));
    }

    #[test]
    fn reciprocal_tempo_scalings_restore_original_bpm() {
        let path = [
            ValueMappingV1::MultiplyIntegerRatio { numerator: 3, denominator: 2 },
            ValueMappingV1::MultiplyIntegerRatio { numerator: 2, denominator: 3 },
        ];
        assert_eq!(apply_mapping_path(&json!(120), &path).unwrap(), json!(120));
    }

    #[test]
    fn channel_swap_is_an_involution() {
        let mut labels = BTreeMap::new();
        labels.insert("left".to_owned(), "right".to_owned());
        labels.insert("right".to_owned(), "left".to_owned());
        let swap = ValueMappingV1::LabelMap { entries: labels };
        assert_eq!(
            apply_mapping_path(&json!("left"), &[swap.clone(), swap]).unwrap(),
            json!("left")
        );
    }

    #[test]
    fn non_commuting_mappings_preserve_transform_order() {
        let scale = ValueMappingV1::MultiplyIntegerRatio { numerator: 2, denominator: 1 };
        let shift = ValueMappingV1::AddInteger { delta: 1 };
        let scale_then_shift = apply_mapping_path(&json!(4), &[scale.clone(), shift.clone()]).unwrap();
        let shift_then_scale = apply_mapping_path(&json!(4), &[shift, scale]).unwrap();
        assert_eq!(scale_then_shift, json!(9));
        assert_eq!(shift_then_scale, json!(10));
        assert_ne!(scale_then_shift, shift_then_scale);
    }

    #[test]
    fn modulo_and_ratio_boundaries_are_checked() {
        assert_eq!(apply_mapping(&json!(10), &ValueMappingV1::ModuloAdd { delta: 5, modulus: 12 }).unwrap(), json!(3));
        assert!(apply_mapping(&json!(121), &ValueMappingV1::MultiplyIntegerRatio { numerator: 3, denominator: 2 }).is_err());
        assert!(apply_mapping(&json!(1), &ValueMappingV1::ModuloAdd { delta: 1, modulus: 0 }).is_err());
    }

    #[test]
    fn duplicate_case_ids_and_unknown_predictions_reject() {
        let case = base_case("dup", CaseStatus::Scored, Some(RelationKind::Invariant), Some(json!(true)), Some(json!(true)), None);
        let pred = prediction(&case, Some(RelationKind::Invariant), Some(json!(true)), Some(json!(true)), None, PredictionStatus::Scored);
        assert!(evaluate(&input(vec![case.clone(), case.clone()], vec![pred.clone()])).unwrap_err().contains("duplicate case_id"));
        let mut unknown = pred;
        unknown.case_id = "unknown".to_owned();
        assert!(evaluate(&input(vec![case], vec![unknown])).unwrap_err().contains("unknown case_id"));
    }
    #[test]
    fn committed_known_answer_fixture_reproduces_exact_semantics() {
        let fixture: MetamorphicEvaluationInputV1 =
            serde_json::from_str(include_str!("../fixtures/known-answer-v0.1.json")).unwrap();
        let report = evaluate(&fixture).unwrap();
        assert_eq!(report.case_count, 12);
        assert_eq!(report.status_accuracy, Some(1.0));
        assert_eq!(report.coverage, Some(1.0));
        assert_eq!(report.invariant_reference_count, 5);
        assert_eq!(report.invariant_accuracy, Some(1.0));
        assert_eq!(report.equivariant_reference_count, 4);
        assert_eq!(report.equivariant_relation_accuracy, Some(1.0));
        assert_eq!(report.non_invariant_reference_count, 1);
        assert_eq!(report.non_invariant_accuracy, Some(1.0));
        assert_eq!(report.evidence_bound_scored_count, 10);
        assert_eq!(report.query_value_exact_accuracy, Some(1.0));
        assert_eq!(report.relation_accuracy, Some(1.0));
        assert_eq!(report.equivariant_mapping_accuracy, Some(1.0));
        assert_eq!(report.false_invariance_count, 0);
        assert_eq!(report.false_equivariance_count, 0);
        assert_eq!(report.false_non_invariance_count, 0);
        assert_eq!(report.false_in_domain_claim_count, 0);
        assert_eq!(report.false_abstention_count, 0);
        assert_eq!(report.evidence_binding_failure_count, 0);
        assert_eq!(report.sample_support_failure_count, 0);
    }

    #[test]
    fn evidence_mismatch_cannot_earn_query_or_relation_credit() {
        let case = base_case(
            "bound-scoring",
            CaseStatus::Scored,
            Some(RelationKind::Invariant),
            Some(json!("major")),
            Some(json!("major")),
            None,
        );
        let mut pred = prediction(
            &case,
            Some(RelationKind::Invariant),
            Some(json!("major")),
            Some(json!("major")),
            None,
            PredictionStatus::Scored,
        );
        pred.source_audio_sha256 = "e".repeat(64);
        let report = evaluate(&input(vec![case], vec![pred])).unwrap();
        assert_eq!(report.status_correct_count, 1);
        assert_eq!(report.evidence_bound_scored_count, 0);
        assert_eq!(report.query_value_exact_count, 0);
        assert_eq!(report.relation_correct_count, 0);
        assert_eq!(report.evidence_binding_failure_count, 1);
    }


}
