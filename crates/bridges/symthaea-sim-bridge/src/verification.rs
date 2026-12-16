// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
//! Claim-scoped numerical verification for external engineering solver runs.
//!
//! Code verification, solution verification, and physical validation are
//! represented independently. A completed report applies only to its exact
//! solver run, intended use, and validity-domain digest. It grants no
//! deployment or actuation authority.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::{ExecutionMode, SimulationResult};

/// Independent evidence dimensions for a numerical engineering claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationDimension {
    /// Test of the numerical implementation against appropriate problems.
    CodeVerification,
    /// Numerical error, convergence, stability, or conservation for this run.
    SolutionVerification,
    /// Comparison of model predictions with relevant physical observations.
    PhysicalValidation,
    /// Calibration and propagation of uncertainty relevant to the claim.
    UncertaintyCharacterization,
    /// Applicability to the declared operating domain.
    IntendedUseAssessment,
}

/// State of one independently reviewable verification check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationStatus {
    Pass,
    Fail,
    Incomplete,
    NotRun,
}

/// One verification obligation and its supporting evidence reference.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerificationCheck {
    /// Stable identifier unique within a report.
    pub check_id: String,
    /// Independent evidence dimension.
    pub dimension: VerificationDimension,
    /// Check outcome.
    pub status: VerificationStatus,
    /// Named procedure used.
    pub method: String,
    /// Immutable reference to a report, artifact, dataset, or receipt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence_ref: Option<String>,
    /// Human-readable qualification note.
    #[serde(default)]
    pub note: String,
}

/// Exact external solver-run identity to which a verification report applies.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SolverRunBinding {
    pub request_id: String,
    pub backend: String,
    pub solver_version: String,
    pub input_digest: String,
    pub output_digest: String,
    pub parser_version: String,
}

impl SolverRunBinding {
    /// Bind a report only to a genuine external-solver result with complete provenance.
    pub fn from_result(result: &SimulationResult) -> Result<Self, VerificationError> {
        if result.evidence.mode != ExecutionMode::ExternalSolver
            || !result.is_engineering_evidence()
        {
            return Err(VerificationError::NotExternalSolverEvidence);
        }
        let evidence = &result.evidence;
        Ok(Self {
            request_id: result.request_id.clone(),
            backend: required(evidence.backend.as_deref(), "backend")?,
            solver_version: required(evidence.solver_version.as_deref(), "solver_version")?,
            input_digest: required(evidence.input_digest.as_deref(), "input_digest")?,
            output_digest: required(evidence.output_digest.as_deref(), "output_digest")?,
            parser_version: required(evidence.parser_version.as_deref(), "parser_version")?,
        })
    }

    fn matches_result(&self, result: &SimulationResult) -> bool {
        self.request_id == result.request_id
            && result.evidence.mode == ExecutionMode::ExternalSolver
            && result.evidence.backend.as_deref() == Some(self.backend.as_str())
            && result.evidence.solver_version.as_deref() == Some(self.solver_version.as_str())
            && result.evidence.input_digest.as_deref() == Some(self.input_digest.as_str())
            && result.evidence.output_digest.as_deref() == Some(self.output_digest.as_str())
            && result.evidence.parser_version.as_deref() == Some(self.parser_version.as_str())
    }
}

/// Verification report bound to one solver run and one declared engineering use.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NumericalVerificationReport {
    pub report_id: String,
    pub claim_id: String,
    pub intended_use_id: String,
    pub validity_domain_digest: String,
    pub binding: SolverRunBinding,
    #[serde(default)]
    pub checks: Vec<VerificationCheck>,
}

/// Evidence obligations required for one narrowly defined intended use.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QualificationProfile {
    pub profile_id: String,
    pub intended_use_id: String,
    pub validity_domain_digest: String,
    pub required_dimensions: Vec<VerificationDimension>,
}

/// Completeness of the declared verification evidence; not deployment authority.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QualificationDecision {
    Contradicted,
    Unresolved,
    CompleteForDeclaredUse,
}

/// Dimension-by-dimension assessment without a weighted aggregate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QualificationAssessment {
    pub decision: QualificationDecision,
    pub satisfied_dimensions: Vec<VerificationDimension>,
    pub failed_dimensions: Vec<VerificationDimension>,
    pub unresolved_dimensions: Vec<VerificationDimension>,
}

impl NumericalVerificationReport {
    /// Ensure report identity matches the exact solver run.
    pub fn validate_for_result(&self, result: &SimulationResult) -> Result<(), VerificationError> {
        non_empty(&self.report_id, "report_id")?;
        non_empty(&self.claim_id, "claim_id")?;
        non_empty(&self.intended_use_id, "intended_use_id")?;
        non_empty(&self.validity_domain_digest, "validity_domain_digest")?;
        if !result.is_engineering_evidence() {
            return Err(VerificationError::NotExternalSolverEvidence);
        }
        if !self.binding.matches_result(result) {
            return Err(VerificationError::SolverRunBindingMismatch);
        }

        let mut ids = HashSet::with_capacity(self.checks.len());
        for check in &self.checks {
            non_empty(&check.check_id, "check_id")?;
            non_empty(&check.method, "method")?;
            if !ids.insert(check.check_id.as_str()) {
                return Err(VerificationError::DuplicateCheckId(check.check_id.clone()));
            }
            if matches!(
                check.status,
                VerificationStatus::Pass | VerificationStatus::Fail
            ) {
                let reference = check.evidence_ref.as_deref().ok_or_else(|| {
                    VerificationError::MissingCheckEvidence(check.check_id.clone())
                })?;
                non_empty(reference, "evidence_ref")?;
            }
        }
        Ok(())
    }

    /// Evaluate evidence against one explicit intended-use profile.
    ///
    /// Completion applies only to this report's exact solver run and validity
    /// domain. It does not establish physical safety or authorize deployment.
    pub fn assess(
        &self,
        result: &SimulationResult,
        profile: &QualificationProfile,
    ) -> Result<QualificationAssessment, VerificationError> {
        self.validate_for_result(result)?;
        profile.validate()?;
        if self.intended_use_id != profile.intended_use_id
            || self.validity_domain_digest != profile.validity_domain_digest
        {
            return Err(VerificationError::ProfileScopeMismatch);
        }

        let mut assessment = QualificationAssessment {
            decision: QualificationDecision::CompleteForDeclaredUse,
            satisfied_dimensions: Vec::new(),
            failed_dimensions: Vec::new(),
            unresolved_dimensions: Vec::new(),
        };

        for dimension in &profile.required_dimensions {
            let checks: Vec<&VerificationCheck> = self
                .checks
                .iter()
                .filter(|check| check.dimension == *dimension)
                .collect();
            if checks.is_empty() {
                assessment.unresolved_dimensions.push(*dimension);
            } else if checks
                .iter()
                .any(|check| check.status == VerificationStatus::Fail)
            {
                assessment.failed_dimensions.push(*dimension);
            } else if checks
                .iter()
                .any(|check| check.status != VerificationStatus::Pass)
            {
                assessment.unresolved_dimensions.push(*dimension);
            } else {
                assessment.satisfied_dimensions.push(*dimension);
            }
        }

        assessment.decision = if !assessment.failed_dimensions.is_empty() {
            QualificationDecision::Contradicted
        } else if !assessment.unresolved_dimensions.is_empty() {
            QualificationDecision::Unresolved
        } else {
            QualificationDecision::CompleteForDeclaredUse
        };
        Ok(assessment)
    }
}

impl QualificationProfile {
    pub fn validate(&self) -> Result<(), VerificationError> {
        non_empty(&self.profile_id, "profile_id")?;
        non_empty(&self.intended_use_id, "intended_use_id")?;
        non_empty(&self.validity_domain_digest, "validity_domain_digest")?;
        if self.required_dimensions.is_empty() {
            return Err(VerificationError::EmptyQualificationProfile);
        }
        let mut seen = HashSet::with_capacity(self.required_dimensions.len());
        for dimension in &self.required_dimensions {
            if !seen.insert(*dimension) {
                return Err(VerificationError::DuplicateRequiredDimension(*dimension));
            }
        }
        Ok(())
    }
}

/// One systematically refined mesh and its scalar quantity of interest.
///
/// Samples are supplied from coarsest to finest, with spacing in one
/// consistent length unit.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GridRefinementSample {
    /// Characteristic mesh spacing (for example, maximum cell diameter).
    pub characteristic_spacing: f64,
    /// Scalar quantity of interest computed on this mesh.
    pub quantity_of_interest: f64,
}

/// Three-grid GCI result for one scalar quantity of interest.
///
/// GCI percentages use the caller-supplied normalization scale. This explicit
/// scale supports near-zero QoIs but must be justified and use consistent units.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GridConvergenceResult {
    pub refinement_ratio: f64,
    pub observed_order: f64,
    pub fine_grid_gci_percent: f64,
    pub medium_grid_gci_percent: f64,
    /// Asymptotic-range indicator; values near one are consistent with the
    /// assumed asymptotic convergence model.
    pub asymptotic_ratio: f64,
}

/// Errors from numerical verification contracts and grid convergence analysis.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum VerificationError {
    #[error("source result is not a complete external-solver result")]
    NotExternalSolverEvidence,
    #[error("solver-run identity does not match the simulation result")]
    SolverRunBindingMismatch,
    #[error("{0} cannot be empty")]
    EmptyField(&'static str),
    #[error("duplicate verification check id: {0}")]
    DuplicateCheckId(String),
    #[error("verification check {0} requires an evidence reference")]
    MissingCheckEvidence(String),
    #[error("qualification profile must require at least one evidence dimension")]
    EmptyQualificationProfile,
    #[error("qualification profile repeats dimension {0:?}")]
    DuplicateRequiredDimension(VerificationDimension),
    #[error("verification report and qualification profile have different scopes")]
    ProfileScopeMismatch,
    #[error("three grid-refinement samples are required")]
    InvalidGridCount,
    #[error("grid spacings must be finite, positive, and strictly decrease")]
    InvalidGridSpacing,
    #[error("grid refinement ratios must be uniform")]
    NonUniformRefinement,
    #[error("quantity-of-interest values must be finite")]
    NonFiniteQuantity,
    #[error("successive QoI differences must be non-zero and have the same sign")]
    NonMonotoneConvergence,
    #[error("observed convergence order is not finite and positive")]
    InvalidObservedOrder,
    #[error("safety factor and normalization scale must be finite and positive")]
    InvalidGciScale,
    #[error("grid convergence calculation produced a non-finite result")]
    NonFiniteGci,
}

/// Evaluate a three-grid GCI study for a scalar quantity of interest.
///
/// This estimator requires three systematically and uniformly refined meshes,
/// monotonic asymptotic convergence, and an unchanged numerical method. It is
/// not applicable to field-error norms, oscillatory convergence, or
/// non-systematic unstructured refinement. GCI is solution-verification
/// evidence only; it neither proves code correctness nor validates the model.
pub fn evaluate_three_grid_gci(
    samples: &[GridRefinementSample],
    safety_factor: f64,
    normalization_scale: f64,
) -> Result<GridConvergenceResult, VerificationError> {
    if samples.len() != 3 {
        return Err(VerificationError::InvalidGridCount);
    }
    if !safety_factor.is_finite()
        || safety_factor <= 0.0
        || !normalization_scale.is_finite()
        || normalization_scale <= 0.0
    {
        return Err(VerificationError::InvalidGciScale);
    }
    if samples.iter().any(|sample| {
        !sample.characteristic_spacing.is_finite() || sample.characteristic_spacing <= 0.0
    }) || !(samples[0].characteristic_spacing > samples[1].characteristic_spacing
        && samples[1].characteristic_spacing > samples[2].characteristic_spacing)
    {
        return Err(VerificationError::InvalidGridSpacing);
    }
    if samples
        .iter()
        .any(|sample| !sample.quantity_of_interest.is_finite())
    {
        return Err(VerificationError::NonFiniteQuantity);
    }

    let ratio_cm = samples[0].characteristic_spacing / samples[1].characteristic_spacing;
    let ratio_mf = samples[1].characteristic_spacing / samples[2].characteristic_spacing;
    let ratio_scale = ratio_cm.max(ratio_mf);
    if (ratio_cm - ratio_mf).abs() > 1.0e-6 * ratio_scale {
        return Err(VerificationError::NonUniformRefinement);
    }
    let ratio = ratio_cm;
    if !ratio.is_finite() || ratio <= 1.0 {
        return Err(VerificationError::InvalidGridSpacing);
    }

    let coarse_to_medium = samples[0].quantity_of_interest - samples[1].quantity_of_interest;
    let medium_to_fine = samples[1].quantity_of_interest - samples[2].quantity_of_interest;
    if coarse_to_medium == 0.0
        || medium_to_fine == 0.0
        || coarse_to_medium.is_sign_positive() != medium_to_fine.is_sign_positive()
    {
        return Err(VerificationError::NonMonotoneConvergence);
    }

    // Difference of logarithms avoids overflow in the ratio of errors.
    let order = (coarse_to_medium.abs().ln() - medium_to_fine.abs().ln()) / ratio.ln();
    if !order.is_finite() || order <= 0.0 {
        return Err(VerificationError::InvalidObservedOrder);
    }
    let ratio_power = ratio.powf(order);
    let denominator = ratio_power - 1.0;
    if !ratio_power.is_finite() || !denominator.is_finite() || denominator <= 0.0 {
        return Err(VerificationError::NonFiniteGci);
    }

    let fine_gci =
        100.0 * safety_factor * (medium_to_fine.abs() / normalization_scale) / denominator;
    let medium_gci =
        100.0 * safety_factor * (coarse_to_medium.abs() / normalization_scale) / denominator;
    let asymptotic_ratio = medium_gci / (ratio_power * fine_gci);
    if !fine_gci.is_finite() || !medium_gci.is_finite() || !asymptotic_ratio.is_finite() {
        return Err(VerificationError::NonFiniteGci);
    }

    Ok(GridConvergenceResult {
        refinement_ratio: ratio,
        observed_order: order,
        fine_grid_gci_percent: fine_gci,
        medium_grid_gci_percent: medium_gci,
        asymptotic_ratio,
    })
}

fn required(value: Option<&str>, field: &'static str) -> Result<String, VerificationError> {
    let value = value.ok_or(VerificationError::EmptyField(field))?;
    non_empty(value, field)?;
    Ok(value.to_owned())
}

fn non_empty(value: &str, field: &'static str) -> Result<(), VerificationError> {
    if value.trim().is_empty() {
        Err(VerificationError::EmptyField(field))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SimulationEvidence, SimulationMetric};

    fn external_result() -> SimulationResult {
        let mut result = SimulationResult::converged("run-001", 0.95);
        result.metrics.push(SimulationMetric {
            name: "midspan_deflection".into(),
            value: 0.012,
            unit: "m".into(),
            uncertainty: None,
        });
        result.evidence = SimulationEvidence {
            mode: ExecutionMode::ExternalSolver,
            backend: Some("mock-fea".into()),
            solver_version: Some("1.2.3".into()),
            input_digest: Some("sha256:input".into()),
            output_digest: Some("sha256:output".into()),
            parser_version: Some("parser-0.1".into()),
        };
        result
    }

    fn check(
        id: &str,
        dimension: VerificationDimension,
        status: VerificationStatus,
    ) -> VerificationCheck {
        VerificationCheck {
            check_id: id.into(),
            dimension,
            status,
            method: "frozen-reference-procedure-v1".into(),
            evidence_ref: matches!(status, VerificationStatus::Pass | VerificationStatus::Fail)
                .then(|| format!("evidence://{id}")),
            note: String::new(),
        }
    }

    fn report(
        result: &SimulationResult,
        checks: Vec<VerificationCheck>,
    ) -> NumericalVerificationReport {
        NumericalVerificationReport {
            report_id: "report-001".into(),
            claim_id: "claim-deflection-001".into(),
            intended_use_id: "screening-only".into(),
            validity_domain_digest: "sha256:validity-domain".into(),
            binding: SolverRunBinding::from_result(result).unwrap(),
            checks,
        }
    }

    fn profile(required_dimensions: Vec<VerificationDimension>) -> QualificationProfile {
        QualificationProfile {
            profile_id: "profile-screening-v1".into(),
            intended_use_id: "screening-only".into(),
            validity_domain_digest: "sha256:validity-domain".into(),
            required_dimensions,
        }
    }

    #[test]
    fn three_grid_gci_recovers_second_order_and_asymptotic_ratio() {
        // Q(h) = 100 + 2h^2; refinement ratio is exactly two.
        let samples = [
            GridRefinementSample {
                characteristic_spacing: 4.0,
                quantity_of_interest: 132.0,
            },
            GridRefinementSample {
                characteristic_spacing: 2.0,
                quantity_of_interest: 108.0,
            },
            GridRefinementSample {
                characteristic_spacing: 1.0,
                quantity_of_interest: 102.0,
            },
        ];
        let result = evaluate_three_grid_gci(&samples, 1.25, 100.0).unwrap();
        assert!((result.observed_order - 2.0).abs() < 1.0e-12);
        assert!((result.fine_grid_gci_percent - 2.5).abs() < 1.0e-12);
        assert!((result.asymptotic_ratio - 1.0).abs() < 1.0e-12);
    }

    #[test]
    fn gci_rejects_wrong_grid_count() {
        let samples = [GridRefinementSample {
            characteristic_spacing: 1.0,
            quantity_of_interest: 1.0,
        }];
        assert_eq!(
            evaluate_three_grid_gci(&samples, 1.25, 1.0),
            Err(VerificationError::InvalidGridCount)
        );
    }

    #[test]
    fn gci_rejects_non_uniform_refinement() {
        let samples = [
            GridRefinementSample {
                characteristic_spacing: 4.0,
                quantity_of_interest: 132.0,
            },
            GridRefinementSample {
                characteristic_spacing: 2.0,
                quantity_of_interest: 108.0,
            },
            GridRefinementSample {
                characteristic_spacing: 0.75,
                quantity_of_interest: 103.0,
            },
        ];
        assert_eq!(
            evaluate_three_grid_gci(&samples, 1.25, 100.0),
            Err(VerificationError::NonUniformRefinement)
        );
    }

    #[test]
    fn gci_rejects_non_monotone_qoi_sequence() {
        let samples = [
            GridRefinementSample {
                characteristic_spacing: 4.0,
                quantity_of_interest: 132.0,
            },
            GridRefinementSample {
                characteristic_spacing: 2.0,
                quantity_of_interest: 138.0,
            },
            GridRefinementSample {
                characteristic_spacing: 1.0,
                quantity_of_interest: 102.0,
            },
        ];
        assert_eq!(
            evaluate_three_grid_gci(&samples, 1.25, 100.0),
            Err(VerificationError::NonMonotoneConvergence)
        );
    }

    #[test]
    fn gci_requires_explicit_positive_normalization() {
        let samples = [
            GridRefinementSample {
                characteristic_spacing: 4.0,
                quantity_of_interest: 132.0,
            },
            GridRefinementSample {
                characteristic_spacing: 2.0,
                quantity_of_interest: 108.0,
            },
            GridRefinementSample {
                characteristic_spacing: 1.0,
                quantity_of_interest: 102.0,
            },
        ];
        assert_eq!(
            evaluate_three_grid_gci(&samples, 1.25, 0.0),
            Err(VerificationError::InvalidGciScale)
        );
    }

    #[test]
    fn explicit_scale_supports_zero_fine_qoi() {
        let samples = [
            GridRefinementSample {
                characteristic_spacing: 4.0,
                quantity_of_interest: 32.0,
            },
            GridRefinementSample {
                characteristic_spacing: 2.0,
                quantity_of_interest: 8.0,
            },
            GridRefinementSample {
                characteristic_spacing: 1.0,
                quantity_of_interest: 2.0,
            },
        ];
        let result = evaluate_three_grid_gci(&samples, 1.25, 1.0).unwrap();
        assert!((result.observed_order - 2.0).abs() < 1.0e-12);
        assert!((result.fine_grid_gci_percent - 250.0).abs() < 1.0e-10);
    }

    #[test]
    fn dry_run_cannot_become_verification_evidence() {
        let result =
            SimulationResult::dry_run("fixture", "mock", 0.9).with_metric("deflection", 0.01, "m");
        assert_eq!(
            SolverRunBinding::from_result(&result),
            Err(VerificationError::NotExternalSolverEvidence)
        );
    }

    #[test]
    fn screening_profile_can_omit_physical_validation_explicitly() {
        let result = external_result();
        let report = report(
            &result,
            vec![
                check(
                    "code-mms",
                    VerificationDimension::CodeVerification,
                    VerificationStatus::Pass,
                ),
                check(
                    "solution-gci",
                    VerificationDimension::SolutionVerification,
                    VerificationStatus::Pass,
                ),
            ],
        );
        let assessed = report
            .assess(
                &result,
                &profile(vec![
                    VerificationDimension::CodeVerification,
                    VerificationDimension::SolutionVerification,
                ]),
            )
            .unwrap();
        assert_eq!(
            assessed.decision,
            QualificationDecision::CompleteForDeclaredUse
        );
        assert!(assessed.failed_dimensions.is_empty());
        assert!(assessed.unresolved_dimensions.is_empty());
    }

    #[test]
    fn physical_claim_remains_unresolved_without_physical_validation() {
        let result = external_result();
        let report = report(
            &result,
            vec![
                check(
                    "code-mms",
                    VerificationDimension::CodeVerification,
                    VerificationStatus::Pass,
                ),
                check(
                    "solution-gci",
                    VerificationDimension::SolutionVerification,
                    VerificationStatus::Pass,
                ),
            ],
        );
        let assessed = report
            .assess(
                &result,
                &profile(vec![
                    VerificationDimension::CodeVerification,
                    VerificationDimension::SolutionVerification,
                    VerificationDimension::PhysicalValidation,
                ]),
            )
            .unwrap();
        assert_eq!(assessed.decision, QualificationDecision::Unresolved);
        assert_eq!(
            assessed.unresolved_dimensions,
            vec![VerificationDimension::PhysicalValidation]
        );
    }

    #[test]
    fn failed_required_dimension_contradicts_claim() {
        let result = external_result();
        let report = report(
            &result,
            vec![
                check(
                    "code-mms",
                    VerificationDimension::CodeVerification,
                    VerificationStatus::Pass,
                ),
                check(
                    "solution-gci",
                    VerificationDimension::SolutionVerification,
                    VerificationStatus::Fail,
                ),
            ],
        );
        let assessed = report
            .assess(
                &result,
                &profile(vec![
                    VerificationDimension::CodeVerification,
                    VerificationDimension::SolutionVerification,
                ]),
            )
            .unwrap();
        assert_eq!(assessed.decision, QualificationDecision::Contradicted);
    }

    #[test]
    fn report_rejects_solver_output_digest_mismatch() {
        let result = external_result();
        let mut report = report(
            &result,
            vec![check(
                "code-mms",
                VerificationDimension::CodeVerification,
                VerificationStatus::Pass,
            )],
        );
        report.binding.output_digest = "sha256:other-output".into();
        assert_eq!(
            report.validate_for_result(&result),
            Err(VerificationError::SolverRunBindingMismatch)
        );
    }

    #[test]
    fn report_rejects_duplicate_check_ids() {
        let result = external_result();
        let repeated = check(
            "same-id",
            VerificationDimension::CodeVerification,
            VerificationStatus::Pass,
        );
        let report = report(&result, vec![repeated.clone(), repeated]);
        assert_eq!(
            report.validate_for_result(&result),
            Err(VerificationError::DuplicateCheckId("same-id".into()))
        );
    }

    #[test]
    fn passing_or_failing_check_requires_evidence_reference() {
        let result = external_result();
        let mut passed = check(
            "code-mms",
            VerificationDimension::CodeVerification,
            VerificationStatus::Pass,
        );
        passed.evidence_ref = None;
        let report = report(&result, vec![passed]);
        assert_eq!(
            report.validate_for_result(&result),
            Err(VerificationError::MissingCheckEvidence("code-mms".into()))
        );
    }

    #[test]
    fn report_rejects_wrong_profile_scope() {
        let result = external_result();
        let report = report(
            &result,
            vec![check(
                "code-mms",
                VerificationDimension::CodeVerification,
                VerificationStatus::Pass,
            )],
        );
        let mut wrong_profile = profile(vec![VerificationDimension::CodeVerification]);
        wrong_profile.validity_domain_digest = "sha256:other-domain".into();
        assert_eq!(
            report.assess(&result, &wrong_profile),
            Err(VerificationError::ProfileScopeMismatch)
        );
    }

    #[test]
    fn profile_rejects_duplicate_required_dimensions() {
        let profile = profile(vec![
            VerificationDimension::CodeVerification,
            VerificationDimension::CodeVerification,
        ]);
        assert_eq!(
            profile.validate(),
            Err(VerificationError::DuplicateRequiredDimension(
                VerificationDimension::CodeVerification
            ))
        );
    }

    #[test]
    fn incomplete_and_not_run_checks_never_satisfy_requirement() {
        let result = external_result();
        for status in [VerificationStatus::NotRun, VerificationStatus::Incomplete] {
            let report = report(
                &result,
                vec![check(
                    "solution-check",
                    VerificationDimension::SolutionVerification,
                    status,
                )],
            );
            let assessed = report
                .assess(
                    &result,
                    &profile(vec![VerificationDimension::SolutionVerification]),
                )
                .unwrap();
            assert_eq!(assessed.decision, QualificationDecision::Unresolved);
        }
    }
}
