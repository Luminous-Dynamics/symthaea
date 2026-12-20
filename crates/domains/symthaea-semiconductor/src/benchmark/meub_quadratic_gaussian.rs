// Copyright (C) 2024-2026 Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
//! Exact first-two-moment propagation for explicitly Gaussian quadratic models.
//!
//! This is a bounded nonlinear bridge between the linear MEUB kernel and
//! general distribution propagation. It is exact only for the declared model
//! Y_i = c_i + b_i^T Z + 1/2 Z^T H_i Z with Z = X - E[X] multivariate Gaussian.
//! It does not infer Gaussianity, qualify physical measurements, or cover
//! arbitrary nonlinear measurement functions.

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

use super::manufacturing_uncertainty_budget::{
    LinearUncertaintyInputV1, MEUB_COVARIANCE_REL_TOLERANCE_V1, MEUB_LINEAR_INPUT_SCHEMA_V1,
    ManufacturingUncertaintyBudgetErrorV1, MeubDependenceKindV1, MeubDependenceModelV1,
    MeubEvaluationStatusV1, covariance_from_dependence, json_sha256, require_text,
    validate_and_symmetrize_covariance, validate_positive_semidefinite,
};

pub const MEUB_QUADRATIC_GAUSSIAN_INPUT_SCHEMA_V1: &str =
    "luminous.semi-bench.meub-quadratic-gaussian-input.v1";
pub const MEUB_QUADRATIC_GAUSSIAN_REPORT_SCHEMA_V1: &str =
    "luminous.semi-bench.meub-quadratic-gaussian-report.v1";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MeubDistributionAssumptionV1 {
    /// A declared model identity. The digest binds its bytes but does not
    /// establish that the physical source distribution is actually Gaussian.
    ExplicitMultivariateGaussian {
        model_ref: String,
        model_sha256: String,
    },
    Unknown {
        reason: String,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuadraticGaussianMultiOutputInputV1 {
    pub schema: String,
    pub input_id: String,
    pub output_measurand_ids: Vec<String>,
    /// V0.1 restriction: every source and output shares this declared unit.
    pub unit: String,
    pub source_ids: Vec<String>,
    pub source_units: Vec<String>,
    pub source_common_cause_ids: Vec<Option<String>>,
    /// Means of the primitive vector X, in the declared unit.
    pub source_means: Vec<f64>,
    /// c_i in Y_i = c_i + b_i^T (X-mu) + 1/2 (X-mu)^T H_i (X-mu).
    pub output_constants: Vec<f64>,
    /// Dimensionless b_i coefficient rows, one row per output.
    pub output_linear_coefficients: Vec<Vec<f64>>,
    /// Symmetric H_i matrices, in inverse declared unit.
    pub output_quadratic_hessians_per_unit: Vec<Vec<Vec<f64>>>,
    pub distribution_assumption: MeubDistributionAssumptionV1,
    pub dependence: MeubDependenceModelV1,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuadraticGaussianMultiOutputReportV1 {
    pub schema: String,
    pub input_id: String,
    pub input_sha256: String,
    pub status: MeubEvaluationStatusV1,
    pub dependence_kind: MeubDependenceKindV1,
    pub indeterminate_reason: Option<String>,
    pub distribution_assumption: MeubDistributionAssumptionV1,
    pub source_ids: Vec<String>,
    pub source_common_cause_ids: Vec<Option<String>>,
    pub source_means: Vec<f64>,
    pub output_measurand_ids: Vec<String>,
    pub unit: String,
    /// E[Y_i] = c_i + 1/2 tr(H_i Sigma).
    pub output_means: Option<Vec<f64>>,
    /// Full Cov(Y_i,Y_j), retaining cross-output covariance.
    pub output_covariance: Option<Vec<Vec<f64>>>,
    pub output_standard_uncertainties: Option<Vec<f64>>,
    /// b_i^T Sigma b_j contribution to joint output covariance.
    pub linear_covariance_contribution: Option<Vec<Vec<f64>>>,
    /// 1/2 tr(H_i Sigma H_j Sigma) contribution to joint output covariance.
    pub quadratic_covariance_contribution: Option<Vec<Vec<f64>>>,
    /// This exact result depends on the explicit multivariate Gaussian model.
    pub exact_only_under_declared_gaussian_quadratic_model: bool,
    pub gaussianity_physically_validated: bool,
    pub source_authority_authenticated: bool,
    pub physical_measurement_qualified: bool,
    pub report_sha256: String,
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn validate_distribution_assumption(
    assumption: &MeubDistributionAssumptionV1,
) -> Result<(), ManufacturingUncertaintyBudgetErrorV1> {
    match assumption {
        MeubDistributionAssumptionV1::ExplicitMultivariateGaussian {
            model_ref,
            model_sha256,
        } => {
            require_text(model_ref, "distribution_assumption.model_ref")?;
            if !valid_sha256(model_sha256) {
                return Err(ManufacturingUncertaintyBudgetErrorV1(
                    "distribution_assumption.model_sha256: expected lowercase SHA-256".into(),
                ));
            }
        }
        MeubDistributionAssumptionV1::Unknown { reason } => {
            require_text(reason, "distribution_assumption.reason")?;
        }
    }
    Ok(())
}

fn validate_quadratic_input_shape(
    input: &QuadraticGaussianMultiOutputInputV1,
) -> Result<(), ManufacturingUncertaintyBudgetErrorV1> {
    if input.schema != MEUB_QUADRATIC_GAUSSIAN_INPUT_SCHEMA_V1 {
        return Err(ManufacturingUncertaintyBudgetErrorV1(
            "quadratic_gaussian.input.schema: unsupported".into(),
        ));
    }
    require_text(&input.input_id, "quadratic_gaussian.input_id")?;
    require_text(&input.unit, "quadratic_gaussian.unit")?;

    let source_count = input.source_ids.len();
    let output_count = input.output_measurand_ids.len();
    if source_count == 0
        || output_count == 0
        || input.source_units.len() != source_count
        || input.source_common_cause_ids.len() != source_count
        || input.source_means.len() != source_count
        || input.output_constants.len() != output_count
        || input.output_linear_coefficients.len() != output_count
        || input.output_quadratic_hessians_per_unit.len() != output_count
        || input
            .output_linear_coefficients
            .iter()
            .any(|row| row.len() != source_count)
        || input
            .output_quadratic_hessians_per_unit
            .iter()
            .any(|matrix| {
                matrix.len() != source_count || matrix.iter().any(|row| row.len() != source_count)
            })
    {
        return Err(ManufacturingUncertaintyBudgetErrorV1(
            "quadratic Gaussian source/output manifests or coefficient dimensions are inconsistent"
                .into(),
        ));
    }

    let mut source_ids = BTreeSet::new();
    for (index, ((source_id, source_unit), (common_cause_id, mean))) in input
        .source_ids
        .iter()
        .zip(input.source_units.iter())
        .zip(
            input
                .source_common_cause_ids
                .iter()
                .zip(input.source_means.iter()),
        )
        .enumerate()
    {
        require_text(source_id, &format!("source_ids[{index}]"))?;
        require_text(source_unit, &format!("source_units[{index}]"))?;
        if !source_ids.insert(source_id.as_str()) {
            return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                "source_ids[{index}]: duplicate source identity"
            )));
        }
        if source_unit != &input.unit {
            return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                "source_units[{index}] differs from the declared output unit"
            )));
        }
        if !mean.is_finite() {
            return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                "source_means[{index}]: expected finite value"
            )));
        }
        if let Some(common_cause_id) = common_cause_id {
            require_text(
                common_cause_id,
                &format!("source_common_cause_ids[{index}]"),
            )?;
        }
    }

    let mut output_ids = BTreeSet::new();
    for (output_index, output_id) in input.output_measurand_ids.iter().enumerate() {
        require_text(output_id, &format!("output_measurand_ids[{output_index}]"))?;
        if !output_ids.insert(output_id.as_str()) {
            return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                "output_measurand_ids[{output_index}]: duplicate output identity"
            )));
        }
        if !input.output_constants[output_index].is_finite() {
            return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                "output_constants[{output_index}]: expected finite value"
            )));
        }
        if input.output_linear_coefficients[output_index]
            .iter()
            .any(|value| !value.is_finite())
        {
            return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                "output_linear_coefficients[{output_index}]: expected finite values"
            )));
        }

        let hessian = &input.output_quadratic_hessians_per_unit[output_index];
        let mut scale = 1.0_f64;
        for row in hessian {
            for value in row {
                if !value.is_finite() {
                    return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                        "output_quadratic_hessians_per_unit[{output_index}]: expected finite values"
                    )));
                }
                scale = scale.max(value.abs());
            }
        }
        let tolerance = MEUB_COVARIANCE_REL_TOLERANCE_V1 * scale;
        for (row_index, row) in hessian.iter().enumerate() {
            for (column_index, value) in row.iter().enumerate().skip(row_index + 1) {
                if (*value - hessian[column_index][row_index]).abs() > tolerance {
                    return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                        "output_quadratic_hessians_per_unit[{output_index}] is asymmetric at [{row_index}][{column_index}]"
                    )));
                }
            }
        }
    }

    validate_distribution_assumption(&input.distribution_assumption)?;
    Ok(())
}

fn matrix_product(
    left: &[Vec<f64>],
    right: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, ManufacturingUncertaintyBudgetErrorV1> {
    let dimension = left.len();
    if dimension == 0
        || right.len() != dimension
        || left.iter().any(|row| row.len() != dimension)
        || right.iter().any(|row| row.len() != dimension)
    {
        return Err(ManufacturingUncertaintyBudgetErrorV1(
            "matrix_product: expected equally sized non-empty square matrices".into(),
        ));
    }
    let mut result = vec![vec![0.0; dimension]; dimension];
    for (row_index, (left_row, result_row)) in left.iter().zip(result.iter_mut()).enumerate() {
        for (column_index, result_value) in result_row.iter_mut().enumerate() {
            let value = left_row
                .iter()
                .zip(right.iter())
                .map(|(left_value, right_row)| *left_value * right_row[column_index])
                .sum::<f64>();
            if !value.is_finite() {
                return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                    "matrix_product produced a non-finite value at [{row_index}][{column_index}]"
                )));
            }
            *result_value = value;
        }
    }
    Ok(result)
}

fn trace_product(
    left: &[Vec<f64>],
    right: &[Vec<f64>],
) -> Result<f64, ManufacturingUncertaintyBudgetErrorV1> {
    let dimension = left.len();
    if dimension == 0
        || right.len() != dimension
        || left.iter().any(|row| row.len() != dimension)
        || right.iter().any(|row| row.len() != dimension)
    {
        return Err(ManufacturingUncertaintyBudgetErrorV1(
            "trace_product: expected equally sized non-empty square matrices".into(),
        ));
    }
    let mut trace = 0.0;
    for (row_index, left_row) in left.iter().enumerate() {
        for (column_index, left_value) in left_row.iter().enumerate() {
            trace += *left_value * right[column_index][row_index];
        }
    }
    if !trace.is_finite() {
        return Err(ManufacturingUncertaintyBudgetErrorV1(
            "trace_product produced a non-finite value".into(),
        ));
    }
    Ok(trace)
}

fn quadratic_report_digest(
    report: &QuadraticGaussianMultiOutputReportV1,
) -> Result<String, ManufacturingUncertaintyBudgetErrorV1> {
    let mut canonical = report.clone();
    canonical.report_sha256.clear();
    json_sha256(&canonical)
}

fn finish_quadratic_report(
    mut report: QuadraticGaussianMultiOutputReportV1,
) -> Result<QuadraticGaussianMultiOutputReportV1, ManufacturingUncertaintyBudgetErrorV1> {
    report.report_sha256 = quadratic_report_digest(&report)?;
    Ok(report)
}

/// Computes exact first two moments of multiple quadratic outputs under the
/// explicitly declared multivariate Gaussian source model.
///
/// With Z = X - mu:
/// E[Y_i] = c_i + 1/2 tr(H_i Sigma)
/// Cov(Y_i,Y_j) = b_i^T Sigma b_j + 1/2 tr(H_i Sigma H_j Sigma).
///
/// The exactness claim is conditional on the Gaussian distribution declaration
/// and quadratic measurement model. This function does not prove either from
/// physical data.
pub fn evaluate_quadratic_gaussian_multi_output_v1(
    input: &QuadraticGaussianMultiOutputInputV1,
) -> Result<QuadraticGaussianMultiOutputReportV1, ManufacturingUncertaintyBudgetErrorV1> {
    validate_quadratic_input_shape(input)?;
    let input_sha256 = json_sha256(input)?;
    let source_count = input.source_ids.len();
    let output_count = input.output_measurand_ids.len();

    // Reuse the scalar MEUB dependence contract; only the ordered source
    // identities, unit, and dependence declaration are material to this call.
    let covariance_input = LinearUncertaintyInputV1 {
        schema: MEUB_LINEAR_INPUT_SCHEMA_V1.into(),
        input_id: input.input_id.clone(),
        output_measurand_id: input.output_measurand_ids[0].clone(),
        output_unit: input.unit.clone(),
        source_ids: input.source_ids.clone(),
        source_units: input.source_units.clone(),
        source_common_cause_ids: input.source_common_cause_ids.clone(),
        output_loadings: vec![0.0; source_count],
        dependence: input.dependence.clone(),
    };
    let (raw_covariance, dependence_kind, mut indeterminate_reason) =
        covariance_from_dependence(&covariance_input)?;
    let mut status = MeubEvaluationStatusV1::Evaluated;
    if dependence_kind == MeubDependenceKindV1::Unknown {
        status = MeubEvaluationStatusV1::Indeterminate;
        indeterminate_reason = indeterminate_reason
            .or_else(|| Some("source covariance/dependence model is unknown".into()));
    }
    if matches!(
        &input.distribution_assumption,
        MeubDistributionAssumptionV1::Unknown { .. }
    ) {
        status = MeubEvaluationStatusV1::Indeterminate;
        if let MeubDistributionAssumptionV1::Unknown { reason } = &input.distribution_assumption {
            indeterminate_reason = Some(reason.clone());
        }
    }

    let mut report = QuadraticGaussianMultiOutputReportV1 {
        schema: MEUB_QUADRATIC_GAUSSIAN_REPORT_SCHEMA_V1.into(),
        input_id: input.input_id.clone(),
        input_sha256,
        status,
        dependence_kind,
        indeterminate_reason,
        distribution_assumption: input.distribution_assumption.clone(),
        source_ids: input.source_ids.clone(),
        source_common_cause_ids: input.source_common_cause_ids.clone(),
        source_means: input.source_means.clone(),
        output_measurand_ids: input.output_measurand_ids.clone(),
        unit: input.unit.clone(),
        output_means: None,
        output_covariance: None,
        output_standard_uncertainties: None,
        linear_covariance_contribution: None,
        quadratic_covariance_contribution: None,
        exact_only_under_declared_gaussian_quadratic_model: true,
        gaussianity_physically_validated: false,
        source_authority_authenticated: false,
        physical_measurement_qualified: false,
        report_sha256: String::new(),
    };

    if status == MeubEvaluationStatusV1::Indeterminate {
        return finish_quadratic_report(report);
    }

    let covariance = validate_and_symmetrize_covariance(&raw_covariance)?;
    let mut hessians = Vec::with_capacity(output_count);
    for hessian in &input.output_quadratic_hessians_per_unit {
        let mut symmetric_hessian = vec![vec![0.0; source_count]; source_count];
        for (row_index, symmetric_row) in symmetric_hessian.iter_mut().enumerate() {
            for (column_index, value) in symmetric_row.iter_mut().enumerate() {
                *value =
                    0.5 * hessian[row_index][column_index] + 0.5 * hessian[column_index][row_index];
            }
        }
        hessians.push(symmetric_hessian);
    }

    let mut hessian_times_covariance = Vec::with_capacity(output_count);
    for hessian in &hessians {
        hessian_times_covariance.push(matrix_product(hessian, &covariance)?);
    }

    let mut output_means = Vec::with_capacity(output_count);
    for (output_index, hessian) in hessians.iter().enumerate() {
        let mean_correction = 0.5 * trace_product(hessian, &covariance)?;
        let output_mean = input.output_constants[output_index] + mean_correction;
        if !output_mean.is_finite() {
            return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                "quadratic Gaussian output mean {output_index} is non-finite"
            )));
        }
        output_means.push(output_mean);
    }

    let mut linear_covariance = vec![vec![0.0; output_count]; output_count];
    let mut quadratic_covariance = vec![vec![0.0; output_count]; output_count];
    let mut output_covariance = vec![vec![0.0; output_count]; output_count];

    let mut sigma_times_linear = Vec::with_capacity(output_count);
    for coefficients in &input.output_linear_coefficients {
        let mut result = vec![0.0; source_count];
        for (row_index, result_value) in result.iter_mut().enumerate() {
            *result_value = covariance[row_index]
                .iter()
                .zip(coefficients.iter())
                .map(|(covariance_value, coefficient)| covariance_value * coefficient)
                .sum::<f64>();
            if !result_value.is_finite() {
                return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                    "Sigma*b multiplication produced a non-finite value for source {row_index}"
                )));
            }
        }
        sigma_times_linear.push(result);
    }

    for (row, linear_row) in input.output_linear_coefficients.iter().enumerate() {
        for (column, sigma_linear_column) in sigma_times_linear.iter().enumerate().skip(row) {
            let linear = linear_row
                .iter()
                .zip(sigma_linear_column.iter())
                .map(|(left, right)| left * right)
                .sum::<f64>();
            let quadratic = 0.5
                * trace_product(
                    &hessian_times_covariance[row],
                    &hessian_times_covariance[column],
                )?;
            let total = linear + quadratic;
            if !linear.is_finite() || !quadratic.is_finite() || !total.is_finite() {
                return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                    "joint quadratic Gaussian covariance is non-finite at [{row}][{column}]"
                )));
            }
            linear_covariance[row][column] = linear;
            linear_covariance[column][row] = linear;
            quadratic_covariance[row][column] = quadratic;
            quadratic_covariance[column][row] = quadratic;
            output_covariance[row][column] = total;
            output_covariance[column][row] = total;
        }
    }

    let mut covariance_scale = 1.0_f64;
    for row in &output_covariance {
        for value in row {
            covariance_scale = covariance_scale.max(value.abs());
        }
    }
    let variance_tolerance = MEUB_COVARIANCE_REL_TOLERANCE_V1 * covariance_scale;
    for (index, row) in output_covariance.iter_mut().enumerate() {
        if row[index] < -variance_tolerance {
            return Err(ManufacturingUncertaintyBudgetErrorV1(format!(
                "quadratic Gaussian marginal variance is negative at output {index}"
            )));
        }
        row[index] = row[index].max(0.0);
    }
    validate_positive_semidefinite(&output_covariance, variance_tolerance)?;

    let output_standard_uncertainties = output_covariance
        .iter()
        .enumerate()
        .map(|(index, row)| row[index].sqrt())
        .collect::<Vec<_>>();

    report.output_means = Some(output_means);
    report.output_covariance = Some(output_covariance);
    report.output_standard_uncertainties = Some(output_standard_uncertainties);
    report.linear_covariance_contribution = Some(linear_covariance);
    report.quadratic_covariance_contribution = Some(quadratic_covariance);
    finish_quadratic_report(report)
}

/// Independently replays the bounded quadratic-Gaussian propagation report.
pub fn verify_quadratic_gaussian_multi_output_report_v1(
    input: &QuadraticGaussianMultiOutputInputV1,
    supplied: &QuadraticGaussianMultiOutputReportV1,
) -> Result<(), ManufacturingUncertaintyBudgetErrorV1> {
    let expected = evaluate_quadratic_gaussian_multi_output_v1(input)?;
    if &expected != supplied {
        return Err(ManufacturingUncertaintyBudgetErrorV1(
            "supplied quadratic-Gaussian MEUB report differs from deterministic replay".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::benchmark::manufacturing_uncertainty_budget::{
        LinearMultiOutputUncertaintyInputV1, evaluate_multi_output_uncertainty_v1,
    };

    const GAUSSIAN_MODEL_REF: &str = "fixture://meub/gaussian-model-v1";
    const GAUSSIAN_MODEL_SHA256: &str =
        "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee";
    const COVARIANCE_REF: &str = "fixture://meub/quadratic-covariance-v1";
    const COVARIANCE_SHA256: &str =
        "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";

    fn gaussian_assumption() -> MeubDistributionAssumptionV1 {
        MeubDistributionAssumptionV1::ExplicitMultivariateGaussian {
            model_ref: GAUSSIAN_MODEL_REF.into(),
            model_sha256: GAUSSIAN_MODEL_SHA256.into(),
        }
    }

    fn one_dimensional_input() -> QuadraticGaussianMultiOutputInputV1 {
        QuadraticGaussianMultiOutputInputV1 {
            schema: MEUB_QUADRATIC_GAUSSIAN_INPUT_SCHEMA_V1.into(),
            input_id: "quadratic-gaussian-one-dimensional".into(),
            output_measurand_ids: vec!["nonlinear-measurand".into()],
            unit: "nm".into(),
            source_ids: vec!["primitive-x".into()],
            source_units: vec!["nm".into()],
            source_common_cause_ids: vec![None],
            source_means: vec![0.0],
            output_constants: vec![10.0],
            output_linear_coefficients: vec![vec![2.0]],
            output_quadratic_hessians_per_unit: vec![vec![vec![0.5]]],
            distribution_assumption: gaussian_assumption(),
            dependence: MeubDependenceModelV1::FullCovariance {
                covariance: vec![vec![4.0]],
                evidence_ref: COVARIANCE_REF.into(),
                evidence_sha256: COVARIANCE_SHA256.into(),
            },
        }
    }

    fn two_dimensional_input() -> QuadraticGaussianMultiOutputInputV1 {
        QuadraticGaussianMultiOutputInputV1 {
            schema: MEUB_QUADRATIC_GAUSSIAN_INPUT_SCHEMA_V1.into(),
            input_id: "quadratic-gaussian-two-output".into(),
            output_measurand_ids: vec!["output-a".into(), "output-b".into()],
            unit: "nm".into(),
            source_ids: vec!["source-x".into(), "source-y".into()],
            source_units: vec!["nm".into(), "nm".into()],
            source_common_cause_ids: vec![
                Some("shared-process-factor:etch".into()),
                Some("shared-process-factor:etch".into()),
            ],
            source_means: vec![0.0, 0.0],
            output_constants: vec![3.0, 5.0],
            output_linear_coefficients: vec![vec![1.0, 0.5], vec![-0.2, 1.2]],
            output_quadratic_hessians_per_unit: vec![
                vec![vec![0.2, 0.05], vec![0.05, 0.1]],
                vec![vec![0.1, -0.02], vec![-0.02, 0.3]],
            ],
            distribution_assumption: gaussian_assumption(),
            dependence: MeubDependenceModelV1::FullCovariance {
                covariance: vec![vec![1.0, 0.3], vec![0.3, 4.0]],
                evidence_ref: COVARIANCE_REF.into(),
                evidence_sha256: COVARIANCE_SHA256.into(),
            },
        }
    }

    #[test]
    fn one_dimensional_quadratic_gaussian_known_answer() {
        let report = evaluate_quadratic_gaussian_multi_output_v1(&one_dimensional_input()).unwrap();
        assert_eq!(report.status, MeubEvaluationStatusV1::Evaluated);
        assert!((report.output_means.as_ref().unwrap()[0] - 11.0).abs() < 1.0e-12);
        let linear = report.linear_covariance_contribution.as_ref().unwrap()[0][0];
        let quadratic = report.quadratic_covariance_contribution.as_ref().unwrap()[0][0];
        assert!((linear - 16.0).abs() < 1.0e-12);
        assert!((quadratic - 2.0).abs() < 1.0e-12);
        assert!((report.output_covariance.as_ref().unwrap()[0][0] - 18.0).abs() < 1.0e-12);
        assert!(
            (report.output_standard_uncertainties.as_ref().unwrap()[0] - 18.0_f64.sqrt()).abs()
                < 1.0e-12
        );
    }

    #[test]
    fn two_output_quadratic_gaussian_joint_known_answer() {
        let input = two_dimensional_input();
        let report = evaluate_quadratic_gaussian_multi_output_v1(&input).unwrap();
        assert_eq!(report.source_ids, input.source_ids);
        assert_eq!(
            report.source_common_cause_ids,
            input.source_common_cause_ids
        );
        let means = report.output_means.as_ref().unwrap();
        assert!((means[0] - 3.315).abs() < 1.0e-12);
        assert!((means[1] - 5.644).abs() < 1.0e-12);
        let covariance = report.output_covariance.as_ref().unwrap();
        assert!((covariance[0][0] - 2.430025).abs() < 1.0e-12);
        assert!((covariance[0][1] - 2.79496).abs() < 1.0e-12);
        assert!((covariance[1][0] - 2.79496).abs() < 1.0e-12);
        assert!((covariance[1][1] - 6.369736).abs() < 1.0e-12);
    }

    #[test]
    fn zero_hessian_reproduces_linear_multi_output_covariance() {
        let mut nonlinear = two_dimensional_input();
        for hessian in &mut nonlinear.output_quadratic_hessians_per_unit {
            for row in hessian {
                row.fill(0.0);
            }
        }
        let nonlinear_report = evaluate_quadratic_gaussian_multi_output_v1(&nonlinear).unwrap();

        let linear = LinearMultiOutputUncertaintyInputV1 {
            schema:
                super::super::manufacturing_uncertainty_budget::MEUB_MULTI_OUTPUT_INPUT_SCHEMA_V1
                    .into(),
            input_id: nonlinear.input_id.clone(),
            output_measurand_ids: nonlinear.output_measurand_ids.clone(),
            output_unit: nonlinear.unit.clone(),
            source_ids: nonlinear.source_ids.clone(),
            source_units: nonlinear.source_units.clone(),
            source_common_cause_ids: nonlinear.source_common_cause_ids.clone(),
            output_loadings: nonlinear.output_linear_coefficients.clone(),
            dependence: nonlinear.dependence.clone(),
        };
        let linear_report = evaluate_multi_output_uncertainty_v1(&linear).unwrap();
        assert_eq!(
            nonlinear_report.output_covariance,
            linear_report.output_covariance
        );
        assert_eq!(
            nonlinear_report.output_means,
            Some(nonlinear.output_constants.clone())
        );
    }

    #[test]
    fn unknown_distribution_or_dependence_is_indeterminate() {
        let mut unknown_distribution = one_dimensional_input();
        unknown_distribution.distribution_assumption = MeubDistributionAssumptionV1::Unknown {
            reason: "Gaussianity is not established".into(),
        };
        let report = evaluate_quadratic_gaussian_multi_output_v1(&unknown_distribution).unwrap();
        assert_eq!(report.status, MeubEvaluationStatusV1::Indeterminate);
        assert_eq!(report.output_covariance, None);

        let mut unknown_dependence = one_dimensional_input();
        unknown_dependence.dependence = MeubDependenceModelV1::Unknown {
            reason: "reference correlation inventory is incomplete".into(),
        };
        let report = evaluate_quadratic_gaussian_multi_output_v1(&unknown_dependence).unwrap();
        assert_eq!(report.status, MeubEvaluationStatusV1::Indeterminate);
        assert_eq!(report.output_means, None);
    }

    #[test]
    fn malformed_hessian_units_dimensions_and_report_tampering_reject() {
        let mut asymmetric = two_dimensional_input();
        asymmetric.output_quadratic_hessians_per_unit[0][0][1] = 0.2;
        assert!(evaluate_quadratic_gaussian_multi_output_v1(&asymmetric).is_err());

        let mut wrong_unit = two_dimensional_input();
        wrong_unit.source_units[1] = "um".into();
        assert!(evaluate_quadratic_gaussian_multi_output_v1(&wrong_unit).is_err());

        let mut wrong_dimension = two_dimensional_input();
        wrong_dimension.output_quadratic_hessians_per_unit[0].pop();
        assert!(evaluate_quadratic_gaussian_multi_output_v1(&wrong_dimension).is_err());

        let input = two_dimensional_input();
        let report = evaluate_quadratic_gaussian_multi_output_v1(&input).unwrap();
        verify_quadratic_gaussian_multi_output_report_v1(&input, &report).unwrap();
        let mut tampered = report;
        tampered.output_covariance.as_mut().unwrap()[0][1] = 0.0;
        assert!(verify_quadratic_gaussian_multi_output_report_v1(&input, &tampered).is_err());
    }

    #[test]
    fn output_and_source_permutations_preserve_permuted_joint_moments() {
        let input = two_dimensional_input();
        let report = evaluate_quadratic_gaussian_multi_output_v1(&input).unwrap();

        let mut source_permuted = input.clone();
        source_permuted.source_ids.swap(0, 1);
        source_permuted.source_units.swap(0, 1);
        source_permuted.source_common_cause_ids.swap(0, 1);
        source_permuted.source_means.swap(0, 1);
        for row in &mut source_permuted.output_linear_coefficients {
            row.swap(0, 1);
        }
        for hessian in &mut source_permuted.output_quadratic_hessians_per_unit {
            hessian.swap(0, 1);
            for row in hessian {
                row.swap(0, 1);
            }
        }
        if let MeubDependenceModelV1::FullCovariance { covariance, .. } =
            &mut source_permuted.dependence
        {
            covariance.swap(0, 1);
            for row in covariance {
                row.swap(0, 1);
            }
        }
        let source_permuted_report =
            evaluate_quadratic_gaussian_multi_output_v1(&source_permuted).unwrap();
        assert_eq!(report.output_means, source_permuted_report.output_means);
        assert_eq!(
            report.output_covariance,
            source_permuted_report.output_covariance
        );

        let mut output_permuted = input;
        output_permuted.output_measurand_ids.swap(0, 1);
        output_permuted.output_constants.swap(0, 1);
        output_permuted.output_linear_coefficients.swap(0, 1);
        output_permuted
            .output_quadratic_hessians_per_unit
            .swap(0, 1);
        let output_permuted_report =
            evaluate_quadratic_gaussian_multi_output_v1(&output_permuted).unwrap();
        let expected = report.output_covariance.unwrap();
        let actual = output_permuted_report.output_covariance.unwrap();
        assert!((expected[0][0] - actual[1][1]).abs() < 1.0e-12);
        assert!((expected[1][1] - actual[0][0]).abs() < 1.0e-12);
        assert!((expected[0][1] - actual[1][0]).abs() < 1.0e-12);
    }
}
