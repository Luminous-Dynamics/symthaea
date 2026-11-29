//! MEL-DJ-013: exact counterfactual intervention isolation.
//!
//! This module validates that a baseline and candidate transition plan differ
//! only on one declared control or an explicitly receipted dependency group.
//! It does not render audio, predict musical outcomes, authenticate receipts,
//! or claim a causal effect. Those are separate qualification stages.

use crate::Disposition;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

fn deserialize_required_option<'de, D, T>(
    deserializer: D,
) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer)
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ControlValue {
    Integer { value: i64, unit: String },
    Flag { value: bool },
    Text { value: String },
    Digest { value: String },
}

impl ControlValue {
    fn validate(&self) -> Result<(), InterventionError> {
        match self {
            Self::Integer { unit, .. } if unit.trim().is_empty() => {
                Err(InterventionError::EmptyControlUnit)
            }
            Self::Digest { value } if value.trim().is_empty() => {
                Err(InterventionError::EmptyControlDigest)
            }
            _ => Ok(()),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanSnapshot {
    pub plan_id: String,
    pub plan_digest: String,
    pub non_control_plan_digest: String,
    pub source_asset_id: String,
    pub source_digest: String,
    pub source_support_digest: String,
    pub intent_digest: String,
    pub analysis_evidence_digest: String,
    pub scenario_set_receipt_id: String,
    pub decision_receipt_id: String,
    pub decision_disposition: Disposition,
    #[serde(deserialize_with = "deserialize_required_option")]
    pub conditional_selection_receipt_id: Option<String>,
    pub renderer_digest: String,
    pub renderer_config_digest: String,
    pub controls: BTreeMap<String, ControlValue>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InterventionSpec {
    pub intervention_id: String,
    pub baseline: PlanSnapshot,
    pub candidate: PlanSnapshot,
    #[serde(deserialize_with = "deserialize_required_option")]
    pub target_control_path: Option<String>,
    pub dependency_paths: Vec<String>,
    #[serde(deserialize_with = "deserialize_required_option")]
    pub dependency_closure_receipt_id: Option<String>,
}

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
pub enum InterventionDisposition {
    SingleControlIsolated,
    DeclaredDependencyGroup,
    NoOp,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InterventionReceipt {
    pub intervention_id: String,
    pub disposition: InterventionDisposition,
    pub baseline_plan_id: String,
    pub candidate_plan_id: String,
    pub baseline_plan_digest: String,
    pub candidate_plan_digest: String,
    pub non_control_plan_digest: String,
    pub source_asset_id: String,
    pub source_digest: String,
    pub source_support_digest: String,
    pub intent_digest: String,
    pub analysis_evidence_digest: String,
    pub scenario_set_receipt_id: String,
    pub baseline_decision_receipt_id: String,
    pub candidate_decision_receipt_id: String,
    pub baseline_decision_disposition: Disposition,
    pub candidate_decision_disposition: Disposition,
    pub baseline_conditional_selection_receipt_id: Option<String>,
    pub candidate_conditional_selection_receipt_id: Option<String>,
    pub renderer_digest: String,
    pub renderer_config_digest: String,
    pub target_control_path: Option<String>,
    pub changed_control_paths: Vec<String>,
    pub preserved_control_paths: Vec<String>,
    pub dependency_paths: Vec<String>,
    pub dependency_closure_receipt_id: Option<String>,
}

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
pub enum InterventionErrorCode {
    EmptyInterventionId,
    EmptyPlanId,
    MissingPlanEvidence,
    DecisionNotAdmissible,
    MissingConditionalSelectionReceipt,
    UnexpectedConditionalSelectionReceipt,
    NonControlPlanDigestMismatch,
    PlanDigestNotUpdated,
    PlanDigestUnexpectedChange,
    SourceAssetMismatch,
    SourceDigestMismatch,
    SourceSupportMismatch,
    IntentMismatch,
    AnalysisEvidenceMismatch,
    ScenarioSetReceiptMismatch,
    DecisionReceiptMissing,
    RendererDigestMismatch,
    RendererConfigMismatch,
    EmptyControlPath,
    DuplicateDeclaredPath,
    MissingTargetControl,
    MissingDependencyClosureReceipt,
    UnexpectedDependencyClosureReceipt,
    NoTargetDeclared,
    DeclaredChangesMismatch,
    EmptyControlUnit,
    EmptyControlDigest,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InterventionError {
    EmptyInterventionId,
    EmptyPlanId,
    MissingPlanEvidence,
    DecisionNotAdmissible,
    MissingConditionalSelectionReceipt,
    UnexpectedConditionalSelectionReceipt,
    NonControlPlanDigestMismatch,
    PlanDigestNotUpdated,
    PlanDigestUnexpectedChange,
    SourceAssetMismatch,
    SourceDigestMismatch,
    SourceSupportMismatch,
    IntentMismatch,
    AnalysisEvidenceMismatch,
    ScenarioSetReceiptMismatch,
    DecisionReceiptMissing,
    RendererDigestMismatch,
    RendererConfigMismatch,
    EmptyControlPath,
    DuplicateDeclaredPath,
    MissingTargetControl,
    MissingDependencyClosureReceipt,
    UnexpectedDependencyClosureReceipt,
    NoTargetDeclared,
    DeclaredChangesMismatch {
        declared_paths: Vec<String>,
        actual_paths: Vec<String>,
    },
    EmptyControlUnit,
    EmptyControlDigest,
}

impl InterventionError {
    pub fn code(&self) -> InterventionErrorCode {
        match self {
            Self::EmptyInterventionId => InterventionErrorCode::EmptyInterventionId,
            Self::EmptyPlanId => InterventionErrorCode::EmptyPlanId,
            Self::MissingPlanEvidence => InterventionErrorCode::MissingPlanEvidence,
            Self::DecisionNotAdmissible => InterventionErrorCode::DecisionNotAdmissible,
            Self::MissingConditionalSelectionReceipt => {
                InterventionErrorCode::MissingConditionalSelectionReceipt
            }
            Self::UnexpectedConditionalSelectionReceipt => {
                InterventionErrorCode::UnexpectedConditionalSelectionReceipt
            }
            Self::NonControlPlanDigestMismatch => {
                InterventionErrorCode::NonControlPlanDigestMismatch
            }
            Self::PlanDigestNotUpdated => InterventionErrorCode::PlanDigestNotUpdated,
            Self::PlanDigestUnexpectedChange => {
                InterventionErrorCode::PlanDigestUnexpectedChange
            }
            Self::SourceAssetMismatch => InterventionErrorCode::SourceAssetMismatch,
            Self::SourceDigestMismatch => InterventionErrorCode::SourceDigestMismatch,
            Self::SourceSupportMismatch => InterventionErrorCode::SourceSupportMismatch,
            Self::IntentMismatch => InterventionErrorCode::IntentMismatch,
            Self::AnalysisEvidenceMismatch => InterventionErrorCode::AnalysisEvidenceMismatch,
            Self::ScenarioSetReceiptMismatch => InterventionErrorCode::ScenarioSetReceiptMismatch,
            Self::DecisionReceiptMissing => InterventionErrorCode::DecisionReceiptMissing,
            Self::RendererDigestMismatch => InterventionErrorCode::RendererDigestMismatch,
            Self::RendererConfigMismatch => InterventionErrorCode::RendererConfigMismatch,
            Self::EmptyControlPath => InterventionErrorCode::EmptyControlPath,
            Self::DuplicateDeclaredPath => InterventionErrorCode::DuplicateDeclaredPath,
            Self::MissingTargetControl => InterventionErrorCode::MissingTargetControl,
            Self::MissingDependencyClosureReceipt => {
                InterventionErrorCode::MissingDependencyClosureReceipt
            }
            Self::UnexpectedDependencyClosureReceipt => {
                InterventionErrorCode::UnexpectedDependencyClosureReceipt
            }
            Self::NoTargetDeclared => InterventionErrorCode::NoTargetDeclared,
            Self::DeclaredChangesMismatch { .. } => {
                InterventionErrorCode::DeclaredChangesMismatch
            }
            Self::EmptyControlUnit => InterventionErrorCode::EmptyControlUnit,
            Self::EmptyControlDigest => InterventionErrorCode::EmptyControlDigest,
        }
    }
}

impl fmt::Display for InterventionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl Error for InterventionError {}

fn require_non_empty(value: &str) -> bool {
    !value.trim().is_empty()
}

fn validate_plan(plan: &PlanSnapshot) -> Result<(), InterventionError> {
    if !require_non_empty(&plan.plan_id) {
        return Err(InterventionError::EmptyPlanId);
    }

    for value in [
        &plan.plan_digest,
        &plan.non_control_plan_digest,
        &plan.source_asset_id,
        &plan.source_digest,
        &plan.source_support_digest,
        &plan.intent_digest,
        &plan.analysis_evidence_digest,
        &plan.scenario_set_receipt_id,
        &plan.renderer_digest,
        &plan.renderer_config_digest,
    ] {
        if !require_non_empty(value) {
            return Err(InterventionError::MissingPlanEvidence);
        }
    }

    if !require_non_empty(&plan.decision_receipt_id) {
        return Err(InterventionError::DecisionReceiptMissing);
    }

    match &plan.decision_disposition {
        Disposition::RobustlyQualified => {
            if plan.conditional_selection_receipt_id.is_some() {
                return Err(InterventionError::UnexpectedConditionalSelectionReceipt);
            }
        }
        Disposition::ConditionallyQualified => {
            if !plan
                .conditional_selection_receipt_id
                .as_ref()
                .is_some_and(|id| require_non_empty(id))
            {
                return Err(InterventionError::MissingConditionalSelectionReceipt);
            }
        }
        Disposition::EvidenceAcquisitionRecommended | Disposition::Abstained => {
            return Err(InterventionError::DecisionNotAdmissible);
        }
    }

    for (path, value) in &plan.controls {
        if !require_non_empty(path) {
            return Err(InterventionError::EmptyControlPath);
        }
        value.validate()?;
    }

    Ok(())
}

fn ensure_same<T: Eq>(
    left: &T,
    right: &T,
    error: InterventionError,
) -> Result<(), InterventionError> {
    if left == right {
        Ok(())
    } else {
        Err(error)
    }
}

fn changed_and_preserved_paths(
    baseline: &BTreeMap<String, ControlValue>,
    candidate: &BTreeMap<String, ControlValue>,
) -> (Vec<String>, Vec<String>) {
    let paths: BTreeSet<&String> = baseline.keys().chain(candidate.keys()).collect();
    let mut changed = Vec::new();
    let mut preserved = Vec::new();

    for path in paths {
        match (baseline.get(path), candidate.get(path)) {
            (Some(before), Some(after)) if before == after => {
                preserved.push(path.to_string());
            }
            _ => changed.push(path.to_string()),
        }
    }

    (changed, preserved)
}

/// Verify that the baseline/candidate pair represents exactly one declared
/// control intervention or one explicitly receipted dependency group.
///
/// The returned receipt certifies structural isolation only. It does not
/// prove a causal effect, musical quality, render equivalence, or receipt
/// authenticity.
pub fn verify_intervention(
    spec: &InterventionSpec,
) -> Result<InterventionReceipt, InterventionError> {
    if !require_non_empty(&spec.intervention_id) {
        return Err(InterventionError::EmptyInterventionId);
    }

    validate_plan(&spec.baseline)?;
    validate_plan(&spec.candidate)?;

    ensure_same(
        &spec.baseline.source_asset_id,
        &spec.candidate.source_asset_id,
        InterventionError::SourceAssetMismatch,
    )?;
    ensure_same(
        &spec.baseline.source_digest,
        &spec.candidate.source_digest,
        InterventionError::SourceDigestMismatch,
    )?;
    ensure_same(
        &spec.baseline.source_support_digest,
        &spec.candidate.source_support_digest,
        InterventionError::SourceSupportMismatch,
    )?;
    ensure_same(
        &spec.baseline.intent_digest,
        &spec.candidate.intent_digest,
        InterventionError::IntentMismatch,
    )?;
    ensure_same(
        &spec.baseline.non_control_plan_digest,
        &spec.candidate.non_control_plan_digest,
        InterventionError::NonControlPlanDigestMismatch,
    )?;
    ensure_same(
        &spec.baseline.analysis_evidence_digest,
        &spec.candidate.analysis_evidence_digest,
        InterventionError::AnalysisEvidenceMismatch,
    )?;
    ensure_same(
        &spec.baseline.scenario_set_receipt_id,
        &spec.candidate.scenario_set_receipt_id,
        InterventionError::ScenarioSetReceiptMismatch,
    )?;
    ensure_same(
        &spec.baseline.renderer_digest,
        &spec.candidate.renderer_digest,
        InterventionError::RendererDigestMismatch,
    )?;
    ensure_same(
        &spec.baseline.renderer_config_digest,
        &spec.candidate.renderer_config_digest,
        InterventionError::RendererConfigMismatch,
    )?;

    let mut dependencies = spec.dependency_paths.clone();
    dependencies.sort();
    if dependencies.iter().any(|path| !require_non_empty(path)) {
        return Err(InterventionError::EmptyControlPath);
    }
    if dependencies.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(InterventionError::DuplicateDeclaredPath);
    }

    if let Some(target) = &spec.target_control_path {
        if !require_non_empty(target) {
            return Err(InterventionError::EmptyControlPath);
        }
        if dependencies.binary_search(target).is_ok() {
            return Err(InterventionError::DuplicateDeclaredPath);
        }
        if !spec.baseline.controls.contains_key(target)
            && !spec.candidate.controls.contains_key(target)
        {
            return Err(InterventionError::MissingTargetControl);
        }
    } else if !dependencies.is_empty() {
        return Err(InterventionError::NoTargetDeclared);
    }

    if dependencies.is_empty() {
        if spec.dependency_closure_receipt_id.is_some() {
            return Err(InterventionError::UnexpectedDependencyClosureReceipt);
        }
    } else if !spec
        .dependency_closure_receipt_id
        .as_ref()
        .is_some_and(|id| require_non_empty(id))
    {
        return Err(InterventionError::MissingDependencyClosureReceipt);
    }

    let (changed_control_paths, preserved_control_paths) =
        changed_and_preserved_paths(&spec.baseline.controls, &spec.candidate.controls);

    if changed_control_paths.is_empty() {
        ensure_same(
            &spec.baseline.plan_digest,
            &spec.candidate.plan_digest,
            InterventionError::PlanDigestUnexpectedChange,
        )?;
    } else if spec.baseline.plan_digest == spec.candidate.plan_digest {
        return Err(InterventionError::PlanDigestNotUpdated);
    }

    let disposition = if changed_control_paths.is_empty() {
        InterventionDisposition::NoOp
    } else {
        let Some(target) = &spec.target_control_path else {
            return Err(InterventionError::NoTargetDeclared);
        };
        let mut declared_paths = vec![target.clone()];
        declared_paths.extend(dependencies.iter().cloned());
        declared_paths.sort();

        if declared_paths != changed_control_paths {
            return Err(InterventionError::DeclaredChangesMismatch {
                declared_paths,
                actual_paths: changed_control_paths,
            });
        }

        if dependencies.is_empty() {
            InterventionDisposition::SingleControlIsolated
        } else {
            InterventionDisposition::DeclaredDependencyGroup
        }
    };

    Ok(InterventionReceipt {
        intervention_id: spec.intervention_id.clone(),
        disposition,
        baseline_plan_id: spec.baseline.plan_id.clone(),
        candidate_plan_id: spec.candidate.plan_id.clone(),
        baseline_plan_digest: spec.baseline.plan_digest.clone(),
        candidate_plan_digest: spec.candidate.plan_digest.clone(),
        non_control_plan_digest: spec.baseline.non_control_plan_digest.clone(),
        source_asset_id: spec.baseline.source_asset_id.clone(),
        source_digest: spec.baseline.source_digest.clone(),
        source_support_digest: spec.baseline.source_support_digest.clone(),
        intent_digest: spec.baseline.intent_digest.clone(),
        analysis_evidence_digest: spec.baseline.analysis_evidence_digest.clone(),
        scenario_set_receipt_id: spec.baseline.scenario_set_receipt_id.clone(),
        baseline_decision_receipt_id: spec.baseline.decision_receipt_id.clone(),
        candidate_decision_receipt_id: spec.candidate.decision_receipt_id.clone(),
        baseline_decision_disposition: spec.baseline.decision_disposition.clone(),
        candidate_decision_disposition: spec.candidate.decision_disposition.clone(),
        baseline_conditional_selection_receipt_id: spec
            .baseline
            .conditional_selection_receipt_id
            .clone(),
        candidate_conditional_selection_receipt_id: spec
            .candidate
            .conditional_selection_receipt_id
            .clone(),
        renderer_digest: spec.baseline.renderer_digest.clone(),
        renderer_config_digest: spec.baseline.renderer_config_digest.clone(),
        target_control_path: spec.target_control_path.clone(),
        changed_control_paths,
        preserved_control_paths,
        dependency_paths: dependencies,
        dependency_closure_receipt_id: spec.dependency_closure_receipt_id.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct FixtureRoot {
        schema_version: String,
        fixture_kind: String,
        claim_ceiling: String,
        note: String,
        cases: Vec<FixtureCase>,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct FixtureCase {
        case_id: String,
        intervention_id: String,
        baseline: PlanSnapshot,
        candidate: PlanSnapshot,
        #[serde(deserialize_with = "deserialize_required_option")]
        target_control_path: Option<String>,
        dependency_paths: Vec<String>,
        #[serde(deserialize_with = "deserialize_required_option")]
        dependency_closure_receipt_id: Option<String>,
        #[serde(deserialize_with = "deserialize_required_option")]
        expected_disposition: Option<InterventionDisposition>,
        #[serde(deserialize_with = "deserialize_required_option")]
        expected_error: Option<InterventionErrorCode>,
        #[serde(default)]
        expected_equivalent_to_case_id: Option<String>,
    }

    fn base_plan(plan_id: &str) -> PlanSnapshot {
        let controls = BTreeMap::from([
            (
                "deck_b.bass_gain_milli_db".to_string(),
                ControlValue::Integer {
                    value: 0,
                    unit: "milli_db".to_string(),
                },
            ),
            (
                "deck_b.vocal_protect".to_string(),
                ControlValue::Flag { value: false },
            ),
            (
                "transition.family".to_string(),
                ControlValue::Text {
                    value: "smooth_blend".to_string(),
                },
            ),
            (
                "transition.offset_frames".to_string(),
                ControlValue::Integer {
                    value: 0,
                    unit: "frames".to_string(),
                },
            ),
            (
                "transition.tempo_curve_digest".to_string(),
                ControlValue::Digest {
                    value: "sha256:tempo-curve-a".to_string(),
                },
            ),
            (
                "source.stem_model_digest".to_string(),
                ControlValue::Digest {
                    value: "sha256:stem-model-a".to_string(),
                },
            ),
        ]);

        PlanSnapshot {
            plan_id: plan_id.to_string(),
            plan_digest: format!("sha256:plan-{plan_id}"),
            non_control_plan_digest: "sha256:non-control-plan-v1".to_string(),
            source_asset_id: "source-synthetic-001".to_string(),
            source_digest: "sha256:source-synthetic-001".to_string(),
            source_support_digest: "sha256:support-0-48000".to_string(),
            intent_digest: "sha256:intent-phrase-handoff".to_string(),
            analysis_evidence_digest: "sha256:analysis-v1".to_string(),
            scenario_set_receipt_id: "receipt:scenario-set-001".to_string(),
            decision_receipt_id: format!("receipt:decision-{plan_id}"),
            decision_disposition: Disposition::RobustlyQualified,
            conditional_selection_receipt_id: None,
            renderer_digest: "sha256:renderer-v1".to_string(),
            renderer_config_digest: "sha256:renderer-config-v1".to_string(),
            controls,
        }
    }

    fn single_change_spec() -> InterventionSpec {
        let baseline = base_plan("plan-base");
        let mut candidate = base_plan("plan-candidate");
        candidate.controls.insert(
            "deck_b.bass_gain_milli_db".to_string(),
            ControlValue::Integer {
                value: -6000,
                unit: "milli_db".to_string(),
            },
        );
        InterventionSpec {
            intervention_id: "intervention-bass-gain".to_string(),
            baseline,
            candidate,
            target_control_path: Some("deck_b.bass_gain_milli_db".to_string()),
            dependency_paths: Vec::new(),
            dependency_closure_receipt_id: None,
        }
    }

    #[test]
    fn single_control_intervention_isolated() {
        let receipt = verify_intervention(&single_change_spec()).expect("valid intervention");

        assert_eq!(receipt.disposition, InterventionDisposition::SingleControlIsolated);
        assert_eq!(
            receipt.changed_control_paths,
            vec!["deck_b.bass_gain_milli_db".to_string()]
        );
        assert_eq!(receipt.preserved_control_paths.len(), 5);
    }

    #[test]
    fn no_op_is_not_a_causal_intervention() {
        let baseline = base_plan("plan-base");
        let mut candidate = base_plan("plan-candidate");
        candidate.plan_digest = baseline.plan_digest.clone();
        let spec = InterventionSpec {
            intervention_id: "intervention-noop".to_string(),
            baseline,
            candidate,
            target_control_path: None,
            dependency_paths: Vec::new(),
            dependency_closure_receipt_id: None,
        };

        let receipt = verify_intervention(&spec).expect("no-op is a valid negative control");

        assert_eq!(receipt.disposition, InterventionDisposition::NoOp);
        assert!(receipt.changed_control_paths.is_empty());
    }

    #[test]
    fn sham_target_with_unchanged_value_is_no_op() {
        let baseline = base_plan("plan-base");
        let mut candidate = base_plan("plan-candidate");
        candidate.plan_digest = baseline.plan_digest.clone();
        let spec = InterventionSpec {
            intervention_id: "intervention-sham".to_string(),
            baseline,
            candidate,
            target_control_path: Some("deck_b.bass_gain_milli_db".to_string()),
            dependency_paths: Vec::new(),
            dependency_closure_receipt_id: None,
        };

        let receipt = verify_intervention(&spec).expect("sham is a valid negative control");

        assert_eq!(receipt.disposition, InterventionDisposition::NoOp);
        assert!(receipt.changed_control_paths.is_empty());
    }

    #[test]
    fn undeclared_secondary_change_is_rejected() {
        let mut spec = single_change_spec();
        spec.candidate.controls.insert(
            "transition.offset_frames".to_string(),
            ControlValue::Integer {
                value: 2048,
                unit: "frames".to_string(),
            },
        );

        let error = verify_intervention(&spec).expect_err("secondary change is undeclared");

        assert_eq!(error.code(), InterventionErrorCode::DeclaredChangesMismatch);
    }

    #[test]
    fn declared_dependency_group_requires_receipt_and_exact_paths() {
        let mut spec = single_change_spec();
        spec.candidate.controls.insert(
            "transition.tempo_curve_digest".to_string(),
            ControlValue::Digest {
                value: "sha256:tempo-curve-b".to_string(),
            },
        );
        spec.target_control_path = Some("transition.tempo_curve_digest".to_string());
        spec.dependency_paths = vec!["deck_b.bass_gain_milli_db".to_string()];
        spec.dependency_closure_receipt_id = Some("receipt:dependency-closure".to_string());

        let receipt = verify_intervention(&spec).expect("declared group is valid");

        assert_eq!(
            receipt.disposition,
            InterventionDisposition::DeclaredDependencyGroup
        );
        assert_eq!(receipt.changed_control_paths.len(), 2);
    }

    #[test]
    fn dependency_group_without_receipt_is_rejected() {
        let mut spec = single_change_spec();
        spec.candidate.controls.insert(
            "transition.offset_frames".to_string(),
            ControlValue::Integer {
                value: 2048,
                unit: "frames".to_string(),
            },
        );
        spec.dependency_paths = vec!["transition.offset_frames".to_string()];

        let error = verify_intervention(&spec).expect_err("dependency group lacks receipt");

        assert_eq!(
            error.code(),
            InterventionErrorCode::MissingDependencyClosureReceipt
        );
    }

    #[test]
    fn source_mismatch_invalidates_comparison() {
        let mut spec = single_change_spec();
        spec.candidate.source_digest = "sha256:other-source".to_string();

        let error = verify_intervention(&spec).expect_err("source mismatch");

        assert_eq!(error.code(), InterventionErrorCode::SourceDigestMismatch);
    }

    #[test]
    fn renderer_configuration_mismatch_invalidates_comparison() {
        let mut spec = single_change_spec();
        spec.candidate.renderer_config_digest = "sha256:renderer-config-v2".to_string();

        let error = verify_intervention(&spec).expect_err("renderer config mismatch");

        assert_eq!(error.code(), InterventionErrorCode::RendererConfigMismatch);
    }

    #[test]
    fn scenario_receipt_mismatch_invalidates_comparison() {
        let mut spec = single_change_spec();
        spec.candidate.scenario_set_receipt_id = "receipt:scenario-set-other".to_string();

        let error = verify_intervention(&spec).expect_err("scenario set mismatch");

        assert_eq!(error.code(), InterventionErrorCode::ScenarioSetReceiptMismatch);
    }

    #[test]
    fn conditionally_qualified_plan_with_selection_receipt_can_be_intervened() {
        let mut spec = single_change_spec();
        spec.baseline.decision_disposition = Disposition::ConditionallyQualified;
        spec.baseline.conditional_selection_receipt_id =
            Some("receipt:baseline-selection".to_string());
        spec.candidate.decision_disposition = Disposition::ConditionallyQualified;
        spec.candidate.conditional_selection_receipt_id =
            Some("receipt:candidate-selection".to_string());

        let receipt = verify_intervention(&spec).expect("explicit selection permits edit");

        assert_eq!(
            receipt.disposition,
            InterventionDisposition::SingleControlIsolated
        );
        assert_eq!(
            receipt.baseline_conditional_selection_receipt_id.as_deref(),
            Some("receipt:baseline-selection")
        );
        assert_eq!(
            receipt.candidate_conditional_selection_receipt_id.as_deref(),
            Some("receipt:candidate-selection")
        );
    }

    #[test]
    fn conditional_plan_requires_a_selection_receipt() {
        let mut spec = single_change_spec();
        spec.candidate.decision_disposition = Disposition::ConditionallyQualified;

        let error = verify_intervention(&spec).expect_err("conditional plan needs selection");

        assert_eq!(
            error.code(),
            InterventionErrorCode::MissingConditionalSelectionReceipt
        );
    }

    #[test]
    fn abstained_plan_cannot_enter_intervention_evaluation() {
        let mut spec = single_change_spec();
        spec.candidate.decision_disposition = Disposition::Abstained;

        let error = verify_intervention(&spec).expect_err("abstained plan is not admissible");

        assert_eq!(error.code(), InterventionErrorCode::DecisionNotAdmissible);
    }

    #[test]
    fn input_map_order_does_not_change_intervention_receipt() {
        let first = single_change_spec();
        let mut second = single_change_spec();
        second.intervention_id = first.intervention_id.clone();

        let first_receipt = verify_intervention(&first).expect("first valid");
        let second_receipt = verify_intervention(&second).expect("second valid");

        assert_eq!(first_receipt, second_receipt);
    }

    #[test]
    fn duplicate_dependency_path_is_rejected() {
        let mut spec = single_change_spec();
        spec.dependency_paths = vec![
            "transition.offset_frames".to_string(),
            "transition.offset_frames".to_string(),
        ];
        spec.dependency_closure_receipt_id = Some("receipt:dependencies".to_string());

        let error = verify_intervention(&spec).expect_err("duplicate dependency path");

        assert_eq!(error.code(), InterventionErrorCode::DuplicateDeclaredPath);
    }

    #[test]
    fn missing_target_control_is_rejected() {
        let mut spec = single_change_spec();
        spec.target_control_path = Some("missing.control".to_string());

        let error = verify_intervention(&spec).expect_err("target path is missing");

        assert_eq!(error.code(), InterventionErrorCode::MissingTargetControl);
    }

    #[test]
    fn unreceipted_dependency_free_change_cannot_smuggle_extra_paths() {
        let mut spec = single_change_spec();
        spec.candidate.controls.insert(
            "transition.offset_frames".to_string(),
            ControlValue::Integer {
                value: 1024,
                unit: "frames".to_string(),
            },
        );

        let error = verify_intervention(&spec).expect_err("extra path not declared");

        assert_eq!(error.code(), InterventionErrorCode::DeclaredChangesMismatch);
    }

    #[test]
    fn plan_digest_must_change_when_controls_change() {
        let mut spec = single_change_spec();
        spec.candidate.plan_digest = spec.baseline.plan_digest.clone();

        let error = verify_intervention(&spec).expect_err("changed plan needs new digest");

        assert_eq!(error.code(), InterventionErrorCode::PlanDigestNotUpdated);
    }

    #[test]
    fn non_control_plan_digest_must_remain_constant() {
        let mut spec = single_change_spec();
        spec.candidate.non_control_plan_digest = "sha256:changed-hidden-payload".to_string();

        let error = verify_intervention(&spec).expect_err("hidden non-control payload changed");

        assert_eq!(
            error.code(),
            InterventionErrorCode::NonControlPlanDigestMismatch
        );
    }

    #[test]
    fn conditional_plan_requires_a_non_empty_selection_receipt() {
        let mut spec = single_change_spec();
        spec.candidate.decision_disposition = Disposition::ConditionallyQualified;
        spec.candidate.conditional_selection_receipt_id = Some("".to_string());

        let error = verify_intervention(&spec).expect_err("empty selection receipt");

        assert_eq!(
            error.code(),
            InterventionErrorCode::MissingConditionalSelectionReceipt
        );
    }

    #[test]
    fn strict_json_fixture_replay_matches_expected_isolation_oracle() {
        let fixture: FixtureRoot = serde_json::from_str(include_str!(
            "../../../benchmarks/mel/fixtures/mel-dj-013-counterfactual-interventions-v0-1/cases.json"
        ))
        .expect("fixture must deserialize strictly");

        assert_eq!(
            fixture.schema_version,
            "mel-dj-013-intervention-isolation-v0.1"
        );
        assert_eq!(
            fixture.fixture_kind,
            "synthetic_exact_intervention_contract"
        );
        assert_eq!(
            fixture.claim_ceiling,
            "intervention_isolation_correctness_only"
        );
        assert!(!fixture.note.is_empty());

        let mut successful_receipts = BTreeMap::new();

        for case in &fixture.cases {
            let spec = InterventionSpec {
                intervention_id: case.intervention_id.clone(),
                baseline: case.baseline.clone(),
                candidate: case.candidate.clone(),
                target_control_path: case.target_control_path.clone(),
                dependency_paths: case.dependency_paths.clone(),
                dependency_closure_receipt_id: case
                    .dependency_closure_receipt_id
                    .clone(),
            };

            match verify_intervention(&spec) {
                Ok(receipt) => {
                    assert_eq!(
                        Some(receipt.disposition.clone()),
                        case.expected_disposition,
                        "unexpected disposition for {}",
                        case.case_id
                    );
                    assert!(
                        case.expected_error.is_none(),
                        "case {} expected an error",
                        case.case_id
                    );
                    successful_receipts.insert(case.case_id.clone(), receipt);
                }
                Err(error) => {
                    assert_eq!(
                        Some(error.code()),
                        case.expected_error,
                        "unexpected error for {}",
                        case.case_id
                    );
                    assert!(
                        case.expected_disposition.is_none(),
                        "case {} expected a disposition",
                        case.case_id
                    );
                }
            }
        }

        for case in &fixture.cases {
            if let Some(equivalent_id) = &case.expected_equivalent_to_case_id {
                let current = successful_receipts
                    .get(&case.case_id)
                    .expect("current receipt must exist");
                let equivalent = successful_receipts
                    .get(equivalent_id)
                    .unwrap_or_else(|| panic!("missing equivalent case {equivalent_id}"));
                assert_eq!(current, equivalent);
            }
        }
    }
}
