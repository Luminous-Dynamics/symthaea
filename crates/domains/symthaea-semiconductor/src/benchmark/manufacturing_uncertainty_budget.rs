// Copyright (C) 2024-2026 Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
//! First bounded numerical slice of the Manufacturing Evidence Uncertainty Budget.
//!
//! This module propagates second moments for a linear measurand with an explicit
//! covariance matrix (or an explicitly evidenced independence declaration).
//! It refuses unknown dependence instead of silently filling covariance with
//! zero. Evidence digests bind content identity only; they do not authenticate
//! issuers, prove calibration traceability, or qualify physical measurements.
//!
//! Nonlinear propagation, distribution/tail claims, source authentication,
//! physical MSA qualification, and bitemporal evidence admission remain outside
//! this numerical kernel and are owned by separate programme components.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use thiserror::Error;

pub const MEUB_LINEAR_INPUT_SCHEMA_V1: &str =
    "luminous.semi-bench.meub-linear-uncertainty-input.v1";
pub const MEUB_LINEAR_REPORT_SCHEMA_V1: &str =
    "luminous.semi-bench.meub-linear-uncertainty-report.v1";

/// Relative tolerance used for symmetry and positive-semidefinite checks.
/// The absolute floor is scaled by max(1, max(abs(covariance_ij))).
pub const MEUB_COVARIANCE_REL_TOLERANCE_V1: f64 = 1.0e-12;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MeubDependenceModelV1 {
    /// A complete, ordered covariance block. Its evidence reference and digest
    /// identify the supplied evidence but do not authenticate its source.
    FullCovariance {
        covariance: Vec<Vec<f64>>,
        evidence_ref: String,
        evidence_sha256: String,
    },
    /// Independence must be separately evidenced; it is never inferred from
    /// distinct source IDs. The variances are the diagonal entries.
    ExplicitIndependence {
        variances: Vec<f64>,
        evidence_ref: String,
        evidence_sha256: String,
    },
    /// There is no admissible covariance/independence model. Evaluation returns
    /// INDETERMINATE rather than substituting a zero-covariance matrix.
    Unknown { reason: String },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeubDependenceKindV1 {
    FullCovariance,
    ExplicitIndependence,
    Unknown,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeubEvaluationStatusV1 {
    Evaluated,
    Indeterminate,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LinearUncertaintyInputV1 {
    pub schema: String,
    pub input_id: String,
    pub output_measurand_id: String,
    pub output_unit: String,
    /// Order is semantically significant and is bound by input_sha256.
    pub source_ids: Vec<String>,
    pub source_units: Vec<String>,
    /// Optional shared physical/common-cause lineage per primitive source.
    pub source_common_cause_ids: Vec<Option<String>>,
    /// Dimensionless coefficients; all source units must equal output_unit.
    pub output_loadings: Vec<f64>,
    pub dependence: MeubDependenceModelV1,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeubSourceContributionV1 {
    pub source_id: String,
    pub common_cause_id: Option<String>,
    pub loading: f64,
    /// (Sigma * loading)_i, in the output unit squared.
    pub covariance_times_loading: f64,
    /// Signed Euler contribution loading_i * (Sigma * loading)_i.
    /// Contributions sum to the reported output variance; correlated terms can
    /// be negative and must not be clipped to zero.
    pub output_variance_contribution: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LinearUncertaintyReportV1 {
    pub schema: String,
    pub input_id: String,
    pub input_sha256: String,
    pub status: MeubEvaluationStatusV1,
    pub dependence_kind: MeubDependenceKindV1,
    pub indeterminate_reason: Option<String>,
    pub output_measurand_id: String,
    pub output_unit: String,
    pub output_variance: Option<f64>,
    pub standard_uncertainty: Option<f64>,
    pub source_contributions: Vec<MeubSourceContributionV1>,
    /// This kernel evaluates covariance/second moments only. It does not prove
    /// Gaussianity, distributional tails, calibration validity, or metrological
    /// traceability.
    pub second_moment_propagation_only: bool,
    pub source_authority_authenticated: bool,
    pub physical_measurement_qualified: bool,
    pub report_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Error)]
#[error("{0}")]
pub struct ManufacturingUncertaintyBudgetErrorV1(pub String);

pub(super) fn require_text(
    value: &str,
    field: &str,
) -> Result<(), ManufacturingUncertaintyBudgetErrorV1> {
    if value.trim().is_empty() {
        return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
            "{field}: expected non-empty text"
        )));
    }
    Ok(())
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub(super) fn json_sha256<T: Serialize + ?Sized>(
    value: &T,
) -> Result<String, ManufacturingUncertaintyBudgetErrorV1> {
    let bytes = serde_json::to_vec(value).map_err(|error| {
        ManufacturingUncertaintyBudgetErrorV1(format!(
            "canonical JSON serialization failed: {error}"
        ))
    })?;
    Ok(sha256_hex(&bytes))
}

fn input_digest(
    input: &LinearUncertaintyInputV1,
) -> Result<String, ManufacturingUncertaintyBudgetErrorV1> {
    json_sha256(input)
}

fn report_digest(
    report: &LinearUncertaintyReportV1,
) -> Result<String, ManufacturingUncertaintyBudgetErrorV1> {
    let mut canonical = report.clone();
    canonical.report_sha256.clear();
    json_sha256(&canonical)
}

fn validate_input_shape(
    input: &LinearUncertaintyInputV1,
) -> Result<(), ManufacturingUncertaintyBudgetErrorV1> {
    if input.schema != MEUB_LINEAR_INPUT_SCHEMA_V1 {
        return Err(ManufacturingUncertaintyBudgetErrorV1(
            "input.schema: unsupported".into(),
        ));
    }
    require_text(&input.input_id, "input.input_id")?;
    require_text(&input.output_measurand_id, "input.output_measurand_id")?;
    require_text(&input.output_unit, "input.output_unit")?;

    let count = input.source_ids.len();
    if count == 0
        || input.source_units.len() != count
        || input.source_common_cause_ids.len() != count
        || input.output_loadings.len() != count
    {
        return Err(ManufacturingUncertaintyBudgetErrorV1(
            "source IDs, units, common-cause IDs and loadings must have the same non-zero length"
                .into(),
        ));
    }

    let mut seen = BTreeSet::new();
    for (index, (((source_id, source_unit), common_cause_id), loading)) in input
        .source_ids
        .iter()
        .zip(input.source_units.iter())
        .zip(input.source_common_cause_ids.iter())
        .zip(input.output_loadings.iter())
        .enumerate()
    {
        require_text(source_id, &format!("source_ids[{index}]"))?;
        require_text(source_unit, &format!("source_units[{index}]"))?;
        if !seen.insert(source_id.as_str()) {
            return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                "source_ids[{index}]: duplicate source identity"
            )));
        }
        if source_unit != &input.output_unit {
            return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                "source_units[{index}] differs from output_unit; explicit unit conversion is outside this linear kernel"
            )));
        }
        if !loading.is_finite() {
            return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                "output_loadings[{index}]: expected finite coefficient"
            )));
        }
        if let Some(common_cause_id) = common_cause_id {
            require_text(
                common_cause_id,
                &format!("source_common_cause_ids[{index}]"),
            )?;
        }
    }

    Ok(())
}

fn validate_dependence_evidence(
    evidence_ref: &str,
    evidence_sha256: &str,
) -> Result<(), ManufacturingUncertaintyBudgetErrorV1> {
    require_text(evidence_ref, "dependence.evidence_ref")?;
    if !valid_sha256(evidence_sha256) {
        return Err(ManufacturingUncertaintyBudgetErrorV1(
            "dependence.evidence_sha256: expected lowercase SHA-256".into(),
        ));
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub(super) struct CovarianceResolutionV1 {
    pub covariance: Vec<Vec<f64>>,
    pub dependence_kind: MeubDependenceKindV1,
    pub indeterminate_reason: Option<String>,
}

pub(super) fn covariance_from_dependence(
    input: &LinearUncertaintyInputV1,
) -> Result<CovarianceResolutionV1, ManufacturingUncertaintyBudgetErrorV1> {
    let count = input.source_ids.len();
    match &input.dependence {
        MeubDependenceModelV1::Unknown { reason } => {
            require_text(reason, "dependence.reason")?;
            Ok(CovarianceResolutionV1 {
                covariance: Vec::new(),
                dependence_kind: MeubDependenceKindV1::Unknown,
                indeterminate_reason: Some(reason.clone()),
            })
        }
        MeubDependenceModelV1::FullCovariance {
            covariance,
            evidence_ref,
            evidence_sha256,
        } => {
            validate_dependence_evidence(evidence_ref, evidence_sha256)?;
            if covariance.len() != count || covariance.iter().any(|row| row.len() != count) {
                return Err(ManufacturingUncertaintyBudgetErrorV1(
                    "dependence.covariance must be square and match the ordered source manifest"
                        .into(),
                ));
            }
            Ok(CovarianceResolutionV1 {
                covariance: covariance.clone(),
                dependence_kind: MeubDependenceKindV1::FullCovariance,
                indeterminate_reason: None,
            })
        }
        MeubDependenceModelV1::ExplicitIndependence {
            variances,
            evidence_ref,
            evidence_sha256,
        } => {
            validate_dependence_evidence(evidence_ref, evidence_sha256)?;
            if variances.len() != count {
                return Err(ManufacturingUncertaintyBudgetErrorV1(
                    "dependence.variances must match the ordered source manifest".into(),
                ));
            }
            let mut covariance = vec![vec![0.0; count]; count];
            for (index, variance) in variances.iter().enumerate() {
                if !variance.is_finite() || *variance < 0.0 {
                    return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                        "dependence.variances[{index}]: expected finite non-negative variance"
                    )));
                }
                covariance[index][index] = *variance;
            }
            Ok(CovarianceResolutionV1 {
                covariance,
                dependence_kind: MeubDependenceKindV1::ExplicitIndependence,
                indeterminate_reason: None,
            })
        }
    }
}

pub(super) fn validate_and_symmetrize_covariance(
    covariance: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, ManufacturingUncertaintyBudgetErrorV1> {
    let count = covariance.len();
    if count == 0 || covariance.iter().any(|row| row.len() != count) {
        return Err(ManufacturingUncertaintyBudgetErrorV1(
            "covariance: expected non-empty square matrix".into(),
        ));
    }

    let mut scale = 1.0_f64;
    for (row_index, row) in covariance.iter().enumerate() {
        for (column_index, value) in row.iter().enumerate() {
            if !value.is_finite() {
                return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                    "covariance[{row_index}][{column_index}]: expected finite value"
                )));
            }
            scale = scale.max(value.abs());
        }
    }
    let tolerance = MEUB_COVARIANCE_REL_TOLERANCE_V1 * scale;
    let mut symmetric = vec![vec![0.0; count]; count];
    for (row_index, (source_row, symmetric_row)) in
        covariance.iter().zip(symmetric.iter_mut()).enumerate()
    {
        for (column_index, value) in source_row.iter().enumerate() {
            let transpose_value = covariance[column_index][row_index];
            if (*value - transpose_value).abs() > tolerance {
                return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                    "covariance is asymmetric at [{row_index}][{column_index}]"
                )));
            }
            symmetric_row[column_index] = 0.5 * *value + 0.5 * transpose_value;
        }
    }

    validate_positive_semidefinite(&symmetric, tolerance)?;
    Ok(symmetric)
}

/// Symmetric diagonal-pivoted Schur-complement PSD check.
///
/// Pivoting on the largest remaining diagonal reduces the numerical
/// sensitivity of semidefinite Cholesky checks to source ordering. No jitter,
/// diagonal loading, or eigenvalue clipping is applied. The declared tolerance
/// is the only accepted numerical relaxation.
pub(super) fn validate_positive_semidefinite(
    matrix: &[Vec<f64>],
    tolerance: f64,
) -> Result<(), ManufacturingUncertaintyBudgetErrorV1> {
    let count = matrix.len();
    let mut schur = matrix.to_vec();

    for pivot in 0..count {
        // A covariance diagonal is a variance and cannot be materially negative.
        for (index, row) in schur.iter().enumerate().skip(pivot) {
            if !row[index].is_finite() || row[index] < -tolerance {
                return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                    "covariance is not positive semidefinite: negative diagonal at {index}"
                )));
            }
        }

        let pivot_index = (pivot..count)
            .max_by(|left, right| schur[*left][*left].total_cmp(&schur[*right][*right]))
            .ok_or_else(|| {
                ManufacturingUncertaintyBudgetErrorV1(
                    "covariance PSD validation encountered an empty pivot range".into(),
                )
            })?;
        let pivot_value = schur[pivot_index][pivot_index];

        if pivot_value <= tolerance {
            // For a PSD matrix, a zero-variance residual direction must have
            // zero covariance with every remaining direction. Anything larger
            // than the declared tolerance is an invalid residual block.
            for residual_row in schur.iter().skip(pivot) {
                for value in residual_row.iter().skip(pivot) {
                    if !value.is_finite() || value.abs() > tolerance {
                        return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                            "covariance has a non-zero residual after semidefinite pivot {pivot}"
                        )));
                    }
                }
            }
            return Ok(());
        }

        if pivot_index != pivot {
            schur.swap(pivot, pivot_index);
            for row in &mut schur {
                row.swap(pivot, pivot_index);
            }
        }

        let diagonal = schur[pivot][pivot];
        if !diagonal.is_finite() || diagonal <= 0.0 {
            return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                "covariance has an invalid pivot at {pivot}"
            )));
        }

        // Update only the upper triangle, then mirror each result. This keeps
        // the Schur complement exactly symmetric in the stored representation.
        for row in (pivot + 1)..count {
            for column in row..count {
                let updated =
                    schur[row][column] - (schur[row][pivot] * schur[column][pivot]) / diagonal;
                if !updated.is_finite() {
                    return Err(ManufacturingUncertaintyBudgetErrorV1(
                        "covariance Schur complement produced a non-finite value".into(),
                    ));
                }
                schur[row][column] = updated;
                schur[column][row] = updated;
            }
        }
    }

    Ok(())
}

fn finish_report(
    mut report: LinearUncertaintyReportV1,
) -> Result<LinearUncertaintyReportV1, ManufacturingUncertaintyBudgetErrorV1> {
    report.report_sha256 = report_digest(&report)?;
    Ok(report)
}

/// Evaluates Var(y) = aᵀΣa for an explicitly supplied source covariance model.
///
/// This returns second-moment propagation only. Unknown dependence produces an
/// INDETERMINATE report, not a zero-covariance approximation. The evidence
/// digest is an identity binding, not proof of issuer authority/authenticity.
pub fn evaluate_linear_uncertainty_v1(
    input: &LinearUncertaintyInputV1,
) -> Result<LinearUncertaintyReportV1, ManufacturingUncertaintyBudgetErrorV1> {
    validate_input_shape(input)?;
    let input_sha256 = input_digest(input)?;
    let CovarianceResolutionV1 {
        covariance,
        dependence_kind,
        indeterminate_reason,
    } = covariance_from_dependence(input)?;

    let mut report = LinearUncertaintyReportV1 {
        schema: MEUB_LINEAR_REPORT_SCHEMA_V1.into(),
        input_id: input.input_id.clone(),
        input_sha256,
        status: MeubEvaluationStatusV1::Indeterminate,
        dependence_kind,
        indeterminate_reason,
        output_measurand_id: input.output_measurand_id.clone(),
        output_unit: input.output_unit.clone(),
        output_variance: None,
        standard_uncertainty: None,
        source_contributions: Vec::new(),
        second_moment_propagation_only: true,
        source_authority_authenticated: false,
        physical_measurement_qualified: false,
        report_sha256: String::new(),
    };

    if dependence_kind == MeubDependenceKindV1::Unknown {
        return finish_report(report);
    }

    let covariance = validate_and_symmetrize_covariance(&covariance)?;
    let count = input.source_ids.len();
    let mut covariance_times_loading = vec![0.0; count];
    for (row_index, (covariance_row, output)) in covariance
        .iter()
        .zip(covariance_times_loading.iter_mut())
        .enumerate()
    {
        let total = covariance_row
            .iter()
            .zip(input.output_loadings.iter())
            .map(|(covariance_value, loading)| covariance_value * loading)
            .sum::<f64>();
        if !total.is_finite() {
            return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                "covariance multiplication produced a non-finite value at row {row_index}"
            )));
        }
        *output = total;
    }

    let mut output_variance = 0.0;
    let mut contributions = Vec::with_capacity(count);
    for (((source_id, loading), covariance_value), common_cause_id) in input
        .source_ids
        .iter()
        .zip(input.output_loadings.iter())
        .zip(covariance_times_loading.iter())
        .zip(input.source_common_cause_ids.iter())
    {
        let contribution = loading * covariance_value;
        if !contribution.is_finite() {
            return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                "source contribution for {source_id} is non-finite"
            )));
        }
        output_variance += contribution;
        contributions.push(MeubSourceContributionV1 {
            source_id: source_id.clone(),
            common_cause_id: common_cause_id.clone(),
            loading: *loading,
            covariance_times_loading: *covariance_value,
            output_variance_contribution: contribution,
        });
    }
    if !output_variance.is_finite() {
        return Err(ManufacturingUncertaintyBudgetErrorV1(
            "output variance is non-finite".into(),
        ));
    }

    let tolerance = MEUB_COVARIANCE_REL_TOLERANCE_V1 * output_variance.abs().max(1.0);
    if output_variance < -tolerance {
        return Err(ManufacturingUncertaintyBudgetErrorV1(
            "computed output variance is negative".into(),
        ));
    }
    let output_variance = output_variance.max(0.0);
    report.status = MeubEvaluationStatusV1::Evaluated;
    report.indeterminate_reason = None;
    report.output_variance = Some(output_variance);
    report.standard_uncertainty = Some(output_variance.sqrt());
    report.source_contributions = contributions;
    finish_report(report)
}

/// Recomputes the report from the exact input and compares every field,
/// including the ordered input digest and report digest.
pub fn verify_linear_uncertainty_report_v1(
    input: &LinearUncertaintyInputV1,
    supplied: &LinearUncertaintyReportV1,
) -> Result<(), ManufacturingUncertaintyBudgetErrorV1> {
    let expected = evaluate_linear_uncertainty_v1(input)?;
    if &expected != supplied {
        return Err(ManufacturingUncertaintyBudgetErrorV1(
            "supplied MEUB report does not match independent deterministic replay".into(),
        ));
    }
    Ok(())
}

pub const MEUB_MULTI_OUTPUT_INPUT_SCHEMA_V1: &str =
    "luminous.semi-bench.meub-multi-output-input.v1";
pub const MEUB_MULTI_OUTPUT_REPORT_SCHEMA_V1: &str =
    "luminous.semi-bench.meub-multi-output-report.v1";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LinearMultiOutputUncertaintyInputV1 {
    pub schema: String,
    pub input_id: String,
    pub output_measurand_ids: Vec<String>,
    /// V0.1 uses one explicit unit for all primitive and output quantities.
    pub output_unit: String,
    /// Ordered primitive uncertainty source manifest.
    pub source_ids: Vec<String>,
    pub source_units: Vec<String>,
    pub source_common_cause_ids: Vec<Option<String>>,
    /// A[i][j] is the loading of source j into output measurand i.
    pub output_loadings: Vec<Vec<f64>>,
    pub dependence: MeubDependenceModelV1,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MultiOutputSourceContributionV1 {
    pub output_measurand_id: String,
    pub source_id: String,
    pub common_cause_id: Option<String>,
    pub loading: f64,
    pub covariance_times_loading: f64,
    /// Signed Euler contribution to this output's marginal variance.
    pub output_variance_contribution: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MultiOutputUncertaintyReportV1 {
    pub schema: String,
    pub input_id: String,
    pub input_sha256: String,
    pub status: MeubEvaluationStatusV1,
    pub dependence_kind: MeubDependenceKindV1,
    pub indeterminate_reason: Option<String>,
    pub output_measurand_ids: Vec<String>,
    pub output_unit: String,
    /// Joint covariance of the output measurands, preserving cross-output terms.
    pub output_covariance: Option<Vec<Vec<f64>>>,
    pub output_standard_uncertainties: Option<Vec<f64>>,
    pub source_contributions: Vec<MultiOutputSourceContributionV1>,
    pub second_moment_propagation_only: bool,
    pub source_authority_authenticated: bool,
    pub physical_measurement_qualified: bool,
    pub report_sha256: String,
}

fn validate_multi_output_input_shape(
    input: &LinearMultiOutputUncertaintyInputV1,
) -> Result<(), ManufacturingUncertaintyBudgetErrorV1> {
    if input.schema != MEUB_MULTI_OUTPUT_INPUT_SCHEMA_V1 {
        return Err(ManufacturingUncertaintyBudgetErrorV1(
            "multi_output.input.schema: unsupported".into(),
        ));
    }
    require_text(&input.input_id, "multi_output.input_id")?;
    require_text(&input.output_unit, "multi_output.output_unit")?;

    let source_count = input.source_ids.len();
    let output_count = input.output_measurand_ids.len();
    if source_count == 0
        || output_count == 0
        || input.source_units.len() != source_count
        || input.source_common_cause_ids.len() != source_count
        || input.output_loadings.len() != output_count
        || input
            .output_loadings
            .iter()
            .any(|row| row.len() != source_count)
    {
        return Err(ManufacturingUncertaintyBudgetErrorV1(
            "multi-output source/output manifests and loading dimensions are inconsistent".into(),
        ));
    }

    let mut source_seen = BTreeSet::new();
    for (index, ((source_id, source_unit), common_cause_id)) in input
        .source_ids
        .iter()
        .zip(input.source_units.iter())
        .zip(input.source_common_cause_ids.iter())
        .enumerate()
    {
        require_text(source_id, &format!("source_ids[{index}]"))?;
        require_text(source_unit, &format!("source_units[{index}]"))?;
        if !source_seen.insert(source_id.as_str()) {
            return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                "source_ids[{index}]: duplicate source identity"
            )));
        }
        if source_unit != &input.output_unit {
            return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                "source_units[{index}] differs from output_unit; explicit unit conversion is outside v0.1"
            )));
        }
        if let Some(common_cause_id) = common_cause_id {
            require_text(
                common_cause_id,
                &format!("source_common_cause_ids[{index}]"),
            )?;
        }
    }

    let mut output_seen = BTreeSet::new();
    for (index, output_id) in input.output_measurand_ids.iter().enumerate() {
        require_text(output_id, &format!("output_measurand_ids[{index}]"))?;
        if !output_seen.insert(output_id.as_str()) {
            return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                "output_measurand_ids[{index}]: duplicate output identity"
            )));
        }
        for (source_index, loading) in input.output_loadings[index].iter().enumerate() {
            if !loading.is_finite() {
                return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                    "output_loadings[{index}][{source_index}]: expected finite coefficient"
                )));
            }
        }
    }
    Ok(())
}

fn multi_output_report_digest(
    report: &MultiOutputUncertaintyReportV1,
) -> Result<String, ManufacturingUncertaintyBudgetErrorV1> {
    let mut canonical = report.clone();
    canonical.report_sha256.clear();
    json_sha256(&canonical)
}

fn finish_multi_output_report(
    mut report: MultiOutputUncertaintyReportV1,
) -> Result<MultiOutputUncertaintyReportV1, ManufacturingUncertaintyBudgetErrorV1> {
    report.report_sha256 = multi_output_report_digest(&report)?;
    Ok(report)
}

/// Computes the joint output covariance:
///
///     Sigma_y = A * Sigma_x * transpose(A)
///
/// V0.1 restricts all sources and outputs to the same declared unit. The
/// evaluator preserves cross-output covariance and signed source contributions.
/// It makes no Gaussianity, tail-probability, source-authenticity or physical
/// measurement-qualification claim.
pub fn evaluate_multi_output_uncertainty_v1(
    input: &LinearMultiOutputUncertaintyInputV1,
) -> Result<MultiOutputUncertaintyReportV1, ManufacturingUncertaintyBudgetErrorV1> {
    validate_multi_output_input_shape(input)?;
    let input_sha256 = json_sha256(input)?;
    let CovarianceResolutionV1 {
        covariance,
        dependence_kind,
        indeterminate_reason,
    } = covariance_from_dependence(&LinearUncertaintyInputV1 {
            schema: MEUB_LINEAR_INPUT_SCHEMA_V1.into(),
            input_id: input.input_id.clone(),
            output_measurand_id: input.output_measurand_ids[0].clone(),
            output_unit: input.output_unit.clone(),
            source_ids: input.source_ids.clone(),
            source_units: input.source_units.clone(),
            source_common_cause_ids: input.source_common_cause_ids.clone(),
            output_loadings: input.output_loadings[0].clone(),
            dependence: input.dependence.clone(),
        })?;

    let mut report = MultiOutputUncertaintyReportV1 {
        schema: MEUB_MULTI_OUTPUT_REPORT_SCHEMA_V1.into(),
        input_id: input.input_id.clone(),
        input_sha256,
        status: MeubEvaluationStatusV1::Indeterminate,
        dependence_kind,
        indeterminate_reason,
        output_measurand_ids: input.output_measurand_ids.clone(),
        output_unit: input.output_unit.clone(),
        output_covariance: None,
        output_standard_uncertainties: None,
        source_contributions: Vec::new(),
        second_moment_propagation_only: true,
        source_authority_authenticated: false,
        physical_measurement_qualified: false,
        report_sha256: String::new(),
    };

    if dependence_kind == MeubDependenceKindV1::Unknown {
        return finish_multi_output_report(report);
    }

    let covariance = validate_and_symmetrize_covariance(&covariance)?;
    let output_count = input.output_measurand_ids.len();
    let source_count = input.source_ids.len();

    // B = A * Sigma_x; retaining B allows auditable per-source contributions.
    let mut covariance_times_loading = vec![vec![0.0; source_count]; output_count];
    for (output_index, (loading_row, result_row)) in input
        .output_loadings
        .iter()
        .zip(covariance_times_loading.iter_mut())
        .enumerate()
    {
        for (source_index, result) in result_row.iter_mut().enumerate() {
            let total = covariance[source_index]
                .iter()
                .zip(loading_row.iter())
                .map(|(covariance_value, loading)| covariance_value * loading)
                .sum::<f64>();
            if !total.is_finite() {
                return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                    "multi-output covariance multiplication produced a non-finite value at output {output_index}, source {source_index}"
                )));
            }
            *result = total;
        }
    }

    let mut output_covariance = vec![vec![0.0; output_count]; output_count];
    let mut covariance_scale = 1.0_f64;
    for (row, row_loading) in input.output_loadings.iter().enumerate() {
        for (column, column_loading) in input.output_loadings.iter().enumerate().skip(row) {
            let value = column_loading
                .iter()
                .zip(covariance_times_loading[row].iter())
                .map(|(loading, covariance_value)| loading * covariance_value)
                .sum::<f64>();
            if !value.is_finite() {
                return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                    "multi-output covariance produced a non-finite value at [{row}][{column}]"
                )));
            }
            output_covariance[row][column] = value;
            output_covariance[column][row] = value;
            covariance_scale = covariance_scale.max(value.abs());
        }
        let _ = row_loading;
    }

    let variance_tolerance = MEUB_COVARIANCE_REL_TOLERANCE_V1 * covariance_scale;
    let mut standard_uncertainties = Vec::with_capacity(output_count);
    for (index, row) in output_covariance.iter_mut().enumerate() {
        let variance = row[index];
        if !variance.is_finite() || variance < -variance_tolerance {
            return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                "multi-output marginal variance is invalid at output {index}"
            )));
        }
        row[index] = variance.max(0.0);
        standard_uncertainties.push(row[index].sqrt());
    }
    validate_positive_semidefinite(&output_covariance, variance_tolerance)?;

    let mut contributions = Vec::with_capacity(output_count * source_count);
    for (output_index, (output_id, loading_row)) in input
        .output_measurand_ids
        .iter()
        .zip(input.output_loadings.iter())
        .enumerate()
    {
        for source_index in 0..source_count {
            let contribution =
                loading_row[source_index] * covariance_times_loading[output_index][source_index];
            if !contribution.is_finite() {
                return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                    "multi-output source contribution is non-finite at output {output_index}, source {source_index}"
                )));
            }
            contributions.push(MultiOutputSourceContributionV1 {
                output_measurand_id: output_id.clone(),
                source_id: input.source_ids[source_index].clone(),
                common_cause_id: input.source_common_cause_ids[source_index].clone(),
                loading: loading_row[source_index],
                covariance_times_loading: covariance_times_loading[output_index][source_index],
                output_variance_contribution: contribution,
            });
        }
    }

    report.status = MeubEvaluationStatusV1::Evaluated;
    report.indeterminate_reason = None;
    report.output_covariance = Some(output_covariance);
    report.output_standard_uncertainties = Some(standard_uncertainties);
    report.source_contributions = contributions;
    finish_multi_output_report(report)
}

/// Recomputes the joint covariance and checks the complete report for equality.
pub fn verify_multi_output_uncertainty_report_v1(
    input: &LinearMultiOutputUncertaintyInputV1,
    supplied: &MultiOutputUncertaintyReportV1,
) -> Result<(), ManufacturingUncertaintyBudgetErrorV1> {
    let expected = evaluate_multi_output_uncertainty_v1(input)?;
    if &expected != supplied {
        return Err(ManufacturingUncertaintyBudgetErrorV1(
            "supplied multi-output MEUB report differs from deterministic replay".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const EVIDENCE_REF: &str = "fixture://meub/covariance-v1";
    const EVIDENCE_SHA256: &str =
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    fn input(dependence: MeubDependenceModelV1) -> LinearUncertaintyInputV1 {
        LinearUncertaintyInputV1 {
            schema: MEUB_LINEAR_INPUT_SCHEMA_V1.into(),
            input_id: "known-answer".into(),
            output_measurand_id: "etch-depth".into(),
            output_unit: "nm".into(),
            source_ids: vec!["source-a".into(), "source-b".into()],
            source_units: vec!["nm".into(), "nm".into()],
            source_common_cause_ids: vec![None, None],
            output_loadings: vec![1.0, 1.0],
            dependence,
        }
    }

    fn shared_reference_input() -> LinearUncertaintyInputV1 {
        LinearUncertaintyInputV1 {
            schema: MEUB_LINEAR_INPUT_SCHEMA_V1.into(),
            input_id: "shared-reference-two-gauges-average".into(),
            output_measurand_id: "etch-depth".into(),
            output_unit: "nm".into(),
            source_ids: vec![
                "reference-standard-offset-r1".into(),
                "gauge-a-repeatability".into(),
                "gauge-b-repeatability".into(),
            ],
            source_units: vec!["nm".into(), "nm".into(), "nm".into()],
            source_common_cause_ids: vec![Some("reference-standard:r1".into()), None, None],
            output_loadings: vec![1.0, 0.5, 0.5],
            dependence: MeubDependenceModelV1::FullCovariance {
                covariance: vec![
                    vec![4.0, 0.0, 0.0],
                    vec![0.0, 1.0, 0.0],
                    vec![0.0, 0.0, 1.0],
                ],
                evidence_ref: EVIDENCE_REF.into(),
                evidence_sha256: EVIDENCE_SHA256.into(),
            },
        }
    }

    #[test]
    fn shared_reference_known_answer_is_not_averaged_away() {
        let correct = evaluate_linear_uncertainty_v1(&shared_reference_input()).unwrap();
        assert_eq!(correct.status, MeubEvaluationStatusV1::Evaluated);
        assert!((correct.output_variance.unwrap() - 4.5).abs() < 1.0e-12);
        assert!((correct.standard_uncertainty.unwrap() - 4.5_f64.sqrt()).abs() < 1.0e-12);
        assert_eq!(correct.source_contributions.len(), 3);
        assert_eq!(
            correct.source_contributions[0].common_cause_id.as_deref(),
            Some("reference-standard:r1")
        );

        let naive = input(MeubDependenceModelV1::FullCovariance {
            covariance: vec![vec![5.0, 0.0], vec![0.0, 5.0]],
            evidence_ref: EVIDENCE_REF.into(),
            evidence_sha256: EVIDENCE_SHA256.into(),
        });
        let mut naive = naive;
        naive.output_loadings = vec![0.5, 0.5];
        let naive_report = evaluate_linear_uncertainty_v1(&naive).unwrap();
        assert!((naive_report.output_variance.unwrap() - 2.5).abs() < 1.0e-12);
        let understatement = 1.0
            - naive_report.standard_uncertainty.unwrap() / correct.standard_uncertainty.unwrap();
        assert!((understatement - 0.2546440075000701).abs() < 1.0e-12);
    }

    #[test]
    fn positive_and_negative_covariance_are_preserved() {
        let positive = input(MeubDependenceModelV1::FullCovariance {
            covariance: vec![vec![1.0, 0.5], vec![0.5, 1.0]],
            evidence_ref: EVIDENCE_REF.into(),
            evidence_sha256: EVIDENCE_SHA256.into(),
        });
        assert!(
            (evaluate_linear_uncertainty_v1(&positive)
                .unwrap()
                .output_variance
                .unwrap()
                - 3.0)
                .abs()
                < 1.0e-12
        );

        let negative = input(MeubDependenceModelV1::FullCovariance {
            covariance: vec![vec![1.0, -0.5], vec![-0.5, 1.0]],
            evidence_ref: EVIDENCE_REF.into(),
            evidence_sha256: EVIDENCE_SHA256.into(),
        });
        assert!(
            (evaluate_linear_uncertainty_v1(&negative)
                .unwrap()
                .output_variance
                .unwrap()
                - 1.0)
                .abs()
                < 1.0e-12
        );
    }

    #[test]
    fn unknown_dependence_is_indeterminate_not_independent() {
        let candidate = input(MeubDependenceModelV1::Unknown {
            reason: "shared reference inventory incomplete".into(),
        });
        let report = evaluate_linear_uncertainty_v1(&candidate).unwrap();
        assert_eq!(report.status, MeubEvaluationStatusV1::Indeterminate);
        assert_eq!(report.output_variance, None);
        assert_eq!(
            report.indeterminate_reason.as_deref(),
            Some("shared reference inventory incomplete")
        );
    }

    #[test]
    fn explicit_independence_requires_a_separate_evidence_binding() {
        let candidate = input(MeubDependenceModelV1::ExplicitIndependence {
            variances: vec![5.0, 5.0],
            evidence_ref: EVIDENCE_REF.into(),
            evidence_sha256: EVIDENCE_SHA256.into(),
        });
        let mut candidate = candidate;
        candidate.output_loadings = vec![0.5, 0.5];
        let report = evaluate_linear_uncertainty_v1(&candidate).unwrap();
        assert_eq!(
            report.dependence_kind,
            MeubDependenceKindV1::ExplicitIndependence
        );
        assert!((report.output_variance.unwrap() - 2.5).abs() < 1.0e-12);

        let mut missing = candidate;
        if let MeubDependenceModelV1::ExplicitIndependence {
            evidence_sha256, ..
        } = &mut missing.dependence
        {
            evidence_sha256.clear();
        }
        assert!(evaluate_linear_uncertainty_v1(&missing).is_err());
    }

    #[test]
    fn covariance_must_be_symmetric_and_positive_semidefinite() {
        let asymmetric = input(MeubDependenceModelV1::FullCovariance {
            covariance: vec![vec![1.0, 0.25], vec![0.0, 1.0]],
            evidence_ref: EVIDENCE_REF.into(),
            evidence_sha256: EVIDENCE_SHA256.into(),
        });
        assert!(evaluate_linear_uncertainty_v1(&asymmetric).is_err());

        let indefinite = input(MeubDependenceModelV1::FullCovariance {
            covariance: vec![vec![1.0, 2.0], vec![2.0, 1.0]],
            evidence_ref: EVIDENCE_REF.into(),
            evidence_sha256: EVIDENCE_SHA256.into(),
        });
        assert!(evaluate_linear_uncertainty_v1(&indefinite).is_err());
    }

    #[test]
    fn dimensions_units_and_finite_values_are_fail_closed() {
        let mut mismatch = shared_reference_input();
        mismatch.source_units[1] = "um".into();
        assert!(evaluate_linear_uncertainty_v1(&mismatch).is_err());

        let mut bad_loading = shared_reference_input();
        bad_loading.output_loadings[0] = f64::NAN;
        assert!(evaluate_linear_uncertainty_v1(&bad_loading).is_err());

        let mut bad_dimensions = shared_reference_input();
        bad_dimensions.output_loadings.pop();
        assert!(evaluate_linear_uncertainty_v1(&bad_dimensions).is_err());
    }

    #[test]
    fn source_identity_and_covariance_digest_are_required() {
        let mut duplicate = shared_reference_input();
        duplicate.source_ids[1] = duplicate.source_ids[0].clone();
        assert!(evaluate_linear_uncertainty_v1(&duplicate).is_err());

        let mut bad_digest = shared_reference_input();
        if let MeubDependenceModelV1::FullCovariance {
            evidence_sha256, ..
        } = &mut bad_digest.dependence
        {
            *evidence_sha256 = "not-a-digest".into();
        }
        assert!(evaluate_linear_uncertainty_v1(&bad_digest).is_err());
    }

    #[test]
    fn replay_binds_ordered_inputs_and_detects_report_tampering() {
        let candidate = shared_reference_input();
        let report = evaluate_linear_uncertainty_v1(&candidate).unwrap();
        verify_linear_uncertainty_report_v1(&candidate, &report).unwrap();

        let mut substituted = candidate.clone();
        substituted.source_ids.swap(0, 1);
        assert!(verify_linear_uncertainty_report_v1(&substituted, &report).is_err());

        let mut tampered = report;
        tampered.output_variance = Some(2.5);
        assert!(verify_linear_uncertainty_report_v1(&candidate, &tampered).is_err());
    }

    #[test]
    fn singular_psd_covariance_and_signed_source_contributions_are_preserved() {
        let singular = input(MeubDependenceModelV1::FullCovariance {
            covariance: vec![vec![1.0, 1.0], vec![1.0, 1.0]],
            evidence_ref: EVIDENCE_REF.into(),
            evidence_sha256: EVIDENCE_SHA256.into(),
        });
        let singular_report = evaluate_linear_uncertainty_v1(&singular).unwrap();
        assert!(singular_report.output_variance.unwrap().abs() < 1.0e-12);

        let mut correlated = input(MeubDependenceModelV1::FullCovariance {
            covariance: vec![vec![1.0, 0.8], vec![0.8, 1.0]],
            evidence_ref: EVIDENCE_REF.into(),
            evidence_sha256: EVIDENCE_SHA256.into(),
        });
        correlated.output_loadings = vec![1.0, -0.5];
        let report = evaluate_linear_uncertainty_v1(&correlated).unwrap();
        assert!((report.output_variance.unwrap() - 0.45).abs() < 1.0e-12);
        assert!(report.source_contributions[1].output_variance_contribution < 0.0);
    }

    #[test]
    fn near_singular_psd_is_permutation_invariant() {
        let original_covariance = vec![vec![1.0e-24, 1.0e-12], vec![1.0e-12, 1.0]];
        let original = input(MeubDependenceModelV1::FullCovariance {
            covariance: original_covariance.clone(),
            evidence_ref: EVIDENCE_REF.into(),
            evidence_sha256: EVIDENCE_SHA256.into(),
        });
        let mut original = original;
        original.output_loadings = vec![1.0, 0.5];
        let original_report = evaluate_linear_uncertainty_v1(&original).unwrap();

        let transposed_order = input(MeubDependenceModelV1::FullCovariance {
            covariance: vec![vec![1.0, 1.0e-12], vec![1.0e-12, 1.0e-24]],
            evidence_ref: EVIDENCE_REF.into(),
            evidence_sha256: EVIDENCE_SHA256.into(),
        });
        let mut transposed_order = transposed_order;
        transposed_order.output_loadings = vec![0.5, 1.0];
        let permuted_report = evaluate_linear_uncertainty_v1(&transposed_order).unwrap();

        let original_variance = original_report.output_variance.unwrap();
        let permuted_variance = permuted_report.output_variance.unwrap();
        assert!((original_variance - permuted_variance).abs() < 1.0e-12);
        assert!((original_variance - 0.250000000001).abs() < 1.0e-12);
    }

    fn multi_output_shared_reference_input() -> LinearMultiOutputUncertaintyInputV1 {
        LinearMultiOutputUncertaintyInputV1 {
            schema: MEUB_MULTI_OUTPUT_INPUT_SCHEMA_V1.into(),
            input_id: "two-gauge-joint-output".into(),
            output_measurand_ids: vec!["gauge-a-result".into(), "gauge-b-result".into()],
            output_unit: "nm".into(),
            source_ids: vec![
                "shared-reference-offset".into(),
                "gauge-a-repeatability".into(),
                "gauge-b-repeatability".into(),
            ],
            source_units: vec!["nm".into(), "nm".into(), "nm".into()],
            source_common_cause_ids: vec![Some("reference-standard:r1".into()), None, None],
            output_loadings: vec![vec![1.0, 1.0, 0.0], vec![1.0, 0.0, 1.0]],
            dependence: MeubDependenceModelV1::FullCovariance {
                covariance: vec![
                    vec![4.0, 0.0, 0.0],
                    vec![0.0, 1.0, 0.0],
                    vec![0.0, 0.0, 1.0],
                ],
                evidence_ref: "fixture://meub/multi-output-covariance".into(),
                evidence_sha256: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
                    .into(),
            },
        }
    }

    #[test]
    fn multi_output_shared_reference_known_answer_preserves_cross_covariance() {
        let input = multi_output_shared_reference_input();
        let report = evaluate_multi_output_uncertainty_v1(&input).unwrap();
        assert_eq!(report.status, MeubEvaluationStatusV1::Evaluated);
        let covariance = report.output_covariance.unwrap();
        assert!((covariance[0][0] - 5.0).abs() < 1.0e-12);
        assert!((covariance[1][1] - 5.0).abs() < 1.0e-12);
        assert!((covariance[0][1] - 4.0).abs() < 1.0e-12);
        assert!((covariance[1][0] - 4.0).abs() < 1.0e-12);
        assert!(
            (report.output_standard_uncertainties.unwrap()[0] - 5.0_f64.sqrt()).abs() < 1.0e-12
        );
        assert_eq!(report.source_contributions.len(), 6);
        assert_eq!(
            report.source_contributions[0].common_cause_id.as_deref(),
            Some("reference-standard:r1")
        );
        let correlation = covariance[0][1] / (covariance[0][0] * covariance[1][1]).sqrt();
        assert!((correlation - 0.8).abs() < 1.0e-12);
        for (output_index, output_measurand_id) in
            input.output_measurand_ids.iter().enumerate()
        {
            let contribution_sum = report
                .source_contributions
                .iter()
                .filter(|item| item.output_measurand_id == *output_measurand_id)
                .map(|item| item.output_variance_contribution)
                .sum::<f64>();
            let marginal_variance = covariance[output_index][output_index];
            assert!((contribution_sum - marginal_variance).abs() < 1.0e-12);
        }
        let variance_of_difference = covariance[0][0] + covariance[1][1] - 2.0 * covariance[0][1];
        assert!((variance_of_difference - 2.0).abs() < 1.0e-12);
    }

    #[test]
    fn multi_output_reproduces_non_diagonal_source_covariance() {
        let mut input = multi_output_shared_reference_input();
        input.source_ids = vec!["source-a".into(), "source-b".into()];
        input.source_units = vec!["nm".into(), "nm".into()];
        input.source_common_cause_ids = vec![None, None];
        input.output_measurand_ids = vec!["output-a".into(), "output-b".into()];
        input.output_loadings = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        input.dependence = MeubDependenceModelV1::FullCovariance {
            covariance: vec![vec![1.0, 0.5], vec![0.5, 1.0]],
            evidence_ref: "fixture://meub/correlated-two-source".into(),
            evidence_sha256: "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
                .into(),
        };
        let report = evaluate_multi_output_uncertainty_v1(&input).unwrap();
        assert!((report.output_covariance.unwrap()[0][1] - 0.5).abs() < 1.0e-12);
    }

    #[test]
    fn multi_output_unknown_dependence_is_indeterminate() {
        let mut input = multi_output_shared_reference_input();
        input.dependence = MeubDependenceModelV1::Unknown {
            reason: "shared calibration dependency is not characterized".into(),
        };
        let report = evaluate_multi_output_uncertainty_v1(&input).unwrap();
        assert_eq!(report.status, MeubEvaluationStatusV1::Indeterminate);
        assert_eq!(report.output_covariance, None);
        assert_eq!(report.output_standard_uncertainties, None);
    }

    #[test]
    fn multi_output_source_permutation_preserves_joint_covariance() {
        let input = multi_output_shared_reference_input();
        let report = evaluate_multi_output_uncertainty_v1(&input).unwrap();

        let mut permuted = input.clone();
        permuted.source_ids = vec![
            input.source_ids[2].clone(),
            input.source_ids[0].clone(),
            input.source_ids[1].clone(),
        ];
        permuted.source_units = vec!["nm".into(), "nm".into(), "nm".into()];
        permuted.source_common_cause_ids = vec![None, Some("reference-standard:r1".into()), None];
        permuted.output_loadings = vec![vec![0.0, 1.0, 1.0], vec![1.0, 1.0, 0.0]];
        permuted.dependence = MeubDependenceModelV1::FullCovariance {
            covariance: vec![
                vec![1.0, 0.0, 0.0],
                vec![0.0, 4.0, 0.0],
                vec![0.0, 0.0, 1.0],
            ],
            evidence_ref: "fixture://meub/multi-output-covariance-permuted".into(),
            evidence_sha256: "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
                .into(),
        };
        let permuted_report = evaluate_multi_output_uncertainty_v1(&permuted).unwrap();
        assert_eq!(report.output_covariance, permuted_report.output_covariance);
    }

    #[test]
    fn multi_output_invalid_units_dimensions_and_tampering_reject() {
        let mut invalid_unit = multi_output_shared_reference_input();
        invalid_unit.source_units[1] = "um".into();
        assert!(evaluate_multi_output_uncertainty_v1(&invalid_unit).is_err());

        let mut invalid_dimensions = multi_output_shared_reference_input();
        invalid_dimensions.output_loadings[0].pop();
        assert!(evaluate_multi_output_uncertainty_v1(&invalid_dimensions).is_err());

        let mut duplicate_output = multi_output_shared_reference_input();
        duplicate_output.output_measurand_ids[1] = duplicate_output.output_measurand_ids[0].clone();
        assert!(evaluate_multi_output_uncertainty_v1(&duplicate_output).is_err());

        let input = multi_output_shared_reference_input();
        let report = evaluate_multi_output_uncertainty_v1(&input).unwrap();
        verify_multi_output_uncertainty_report_v1(&input, &report).unwrap();
        let mut tampered = report;
        tampered.output_covariance.as_mut().unwrap()[0][1] = 0.0;
        assert!(verify_multi_output_uncertainty_report_v1(&input, &tampered).is_err());
    }

    #[test]
    fn non_finite_covariance_is_rejected() {
        let invalid = input(MeubDependenceModelV1::FullCovariance {
            covariance: vec![vec![1.0, f64::NAN], vec![f64::NAN, 1.0]],
            evidence_ref: EVIDENCE_REF.into(),
            evidence_sha256: EVIDENCE_SHA256.into(),
        });
        assert!(evaluate_linear_uncertainty_v1(&invalid).is_err());
    }
}
