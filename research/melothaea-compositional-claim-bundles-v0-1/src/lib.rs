#![forbid(unsafe_code)]

//! Non-compensatory composition of independently qualified property reports.
//!
//! Atomic property evaluation remains owned by MEL-HEAR-022. This crate
//! verifies each report digest and composes required Preserve/Change obligations
//! without averaging or compensating across properties. Confirmatory status
//! additionally requires a pre-registered external family-adjustment receipt;
//! this crate validates its bindings but does not calculate multiplicity control
//! or authenticate the external verifier.

use melothaea_property_effect_evaluator::{
    DispositionV1, EvaluationReportV1, ExpectedEffectV1,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

const CASE_SCHEMA: &str = "mel-hear-023-claim-bundle-case-v0.1";
const REPORT_SCHEMA: &str = "mel-hear-023-claim-bundle-report-v0.1";
const SCALAR_REPORT_SCHEMA: &str = "mel-hear-022-property-effect-report-v0.1";
const FAMILY_SCHEMA: &str = "mel-hear-023-family-adjustment-receipt-v0.1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClaimModeV1 {
    Exploratory,
    Confirmatory,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemberRoleV1 {
    Preserve,
    Change,
    Allowed,
    Monitor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BundleDispositionV1 {
    Supported,
    Contradicted,
    Indeterminate,
    Invalid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfirmationStatusV1 {
    NotRequested,
    ExploratoryOnly,
    ConfirmatoryReceiptBoundUnverified,
    ConfirmatoryBlocked,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClaimMemberV1 {
    pub member_id: String,
    pub property_id: String,
    pub canonical_property_query_sha256: String,
    pub role: MemberRoleV1,
    pub required: bool,
    pub scalar_report: EvaluationReportV1,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FamilyMemberResultV1 {
    pub scalar_report_sha256: String,
    pub adjusted_decision_receipt_sha256: String,
    /// Produced by the external multiplicity authority after adjustment.
    pub receipt_claimed_familywise_qualified: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FamilyAdjustmentReceiptV1 {
    pub schema_version: String,
    pub family_id: String,
    pub bundle_id: String,
    pub canonical_task_query_sha256: String,
    pub source_scope_sha256: String,
    pub family_definition_sha256: String,
    pub adjustment_profile_id: String,
    pub adjustment_profile_sha256: String,
    pub familywise_alpha: f64,
    pub registered_at_unix_ms: u64,
    pub sampling_design_receipt_sha256: String,
    pub verifier_authority_sha256: String,
    pub verifier_receipt_sha256: String,
    pub member_results: Vec<FamilyMemberResultV1>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClaimBundleV1 {
    pub schema_version: String,
    pub bundle_id: String,
    pub canonical_task_query_sha256: String,
    pub source_scope_sha256: String,
    pub source_audio_sha256: String,
    pub output_audio_sha256: String,
    pub claim_mode: ClaimModeV1,
    pub members: Vec<ClaimMemberV1>,
    pub family_adjustment: Option<FamilyAdjustmentReceiptV1>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleMemberAssessmentV1 {
    pub member_id: String,
    pub property_id: String,
    pub canonical_property_query_sha256: String,
    pub role: MemberRoleV1,
    pub required: bool,
    pub scalar_report_sha256: String,
    pub scalar_disposition: DispositionV1,
    pub expected_effect: ExpectedEffectV1,
    pub receipt_claimed_familywise_qualified: Option<bool>,
    pub adjusted_decision_receipt_sha256: Option<String>,
    pub measurement_acquired_at_unix_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleAssessmentPayloadV1 {
    pub schema_version: String,
    pub bundle_id: String,
    pub canonical_task_query_sha256: String,
    pub source_scope_sha256: String,
    pub source_audio_sha256: String,
    pub output_audio_sha256: String,
    pub claim_mode: ClaimModeV1,
    pub logical_disposition: BundleDispositionV1,
    pub confirmation_status: ConfirmationStatusV1,
    pub member_count: usize,
    pub required_member_count: usize,
    pub supported_required_count: usize,
    pub contradicted_required_count: usize,
    pub indeterminate_required_count: usize,
    pub invalid_required_count: usize,
    pub allowed_member_count: usize,
    pub monitor_member_count: usize,
    pub family_id: Option<String>,
    pub family_definition_sha256: Option<String>,
    pub adjustment_profile_id: Option<String>,
    pub adjustment_profile_sha256: Option<String>,
    pub familywise_alpha: Option<f64>,
    pub family_registered_at_unix_ms: Option<u64>,
    pub sampling_design_receipt_sha256: Option<String>,
    pub family_verifier_authority_sha256: Option<String>,
    pub family_adjustment_verifier_receipt_sha256: Option<String>,
    pub members: Vec<BundleMemberAssessmentV1>,
    pub claim_boundary: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleReportV1 {
    pub assessment: BundleAssessmentPayloadV1,
    pub report_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BundleError {
    InvalidSchema,
    InvalidIdentifier(&'static str),
    InvalidDigest(&'static str),
    InvalidBundle,
    DuplicateMember(&'static str),
    EmptyRequiredSet,
    InvalidScalarReport,
    ScalarReportDigestMismatch,
    ScalarReportBindingMismatch(&'static str),
    RoleEffectMismatch(&'static str),
    InvalidFamilyReceipt(&'static str),
    FamilyMemberSetMismatch,
    FamilyRegistrationAfterMeasurement,
    InvalidFamilyAlpha,
    JsonSerialization,
}

impl fmt::Display for BundleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSchema => write!(f, "unsupported claim-bundle schema"),
            Self::InvalidIdentifier(field) => write!(f, "{field} must not be empty"),
            Self::InvalidDigest(field) => write!(f, "{field} must be lowercase SHA-256"),
            Self::InvalidBundle => write!(f, "claim bundle invariants do not hold"),
            Self::DuplicateMember(field) => write!(f, "duplicate {field}"),
            Self::EmptyRequiredSet => write!(f, "bundle must contain at least one required obligation"),
            Self::InvalidScalarReport => write!(f, "embedded MEL-HEAR-022 scalar report is invalid"),
            Self::ScalarReportDigestMismatch => write!(f, "scalar report digest does not match its assessment payload"),
            Self::ScalarReportBindingMismatch(field) => write!(f, "scalar report {field} does not match bundle/member"),
            Self::RoleEffectMismatch(field) => write!(f, "member role conflicts with scalar expected effect: {field}"),
            Self::InvalidFamilyReceipt(field) => write!(f, "family-adjustment receipt {field} is invalid"),
            Self::FamilyMemberSetMismatch => write!(f, "family receipt must cover exactly the required scalar reports"),
            Self::FamilyRegistrationAfterMeasurement => write!(f, "family definition was registered after a member measurement"),
            Self::InvalidFamilyAlpha => write!(f, "family-wise alpha must be finite and strictly between zero and one"),
            Self::JsonSerialization => write!(f, "bundle report could not be serialized deterministically"),
        }
    }
}

impl Error for BundleError {}

fn check_id(value: &str, field: &'static str) -> Result<(), BundleError> {
    if value.trim().is_empty() {
        Err(BundleError::InvalidIdentifier(field))
    } else {
        Ok(())
    }
}

fn check_digest(value: &str, field: &'static str) -> Result<(), BundleError> {
    if value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        Ok(())
    } else {
        Err(BundleError::InvalidDigest(field))
    }
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn verify_scalar_report(report: &EvaluationReportV1) -> Result<(), BundleError> {
    if report.assessment.schema_version != SCALAR_REPORT_SCHEMA
        || report.assessment.case_id.trim().is_empty()
        || report.assessment.property_id.trim().is_empty()
    {
        return Err(BundleError::InvalidScalarReport);
    }
    for (value, field) in [
        (report.assessment.canonical_query_sha256.as_str(), "canonical_query_sha256"),
        (report.assessment.intervention_manifest_sha256.as_str(), "intervention_manifest_sha256"),
        (report.assessment.intervention_execution_receipt_sha256.as_str(), "intervention_execution_receipt_sha256"),
        (report.assessment.intervention_validation_report_sha256.as_str(), "intervention_validation_report_sha256"),
        (report.assessment.source_window_receipt_sha256.as_str(), "source_window_receipt_sha256"),
        (report.assessment.output_window_receipt_sha256.as_str(), "output_window_receipt_sha256"),
        (report.assessment.source_audio_sha256.as_str(), "source_audio_sha256"),
        (report.assessment.output_audio_sha256.as_str(), "output_audio_sha256"),
        (report.assessment.method_sha256.as_str(), "method_sha256"),
        (report.assessment.calibration_sha256.as_str(), "calibration_sha256"),
        (report.assessment.margin_authority_sha256.as_str(), "margin_authority_sha256"),
        (report.assessment.preregistration_protocol_sha256.as_str(), "preregistration_protocol_sha256"),
        (report.assessment.dependence_design_sha256.as_str(), "dependence_design_sha256"),
        (report.assessment.selection_protocol_sha256.as_str(), "selection_protocol_sha256"),
    ] {
        check_digest(value, field)?;
    }
    if report.assessment.measurement_acquired_at_unix_ms == 0 {
        return Err(BundleError::InvalidScalarReport);
    }
    let payload = serde_json::to_vec(&report.assessment)
        .map_err(|_| BundleError::JsonSerialization)?;
    if sha256(&payload) != report.report_sha256 {
        return Err(BundleError::ScalarReportDigestMismatch);
    }
    Ok(())
}

fn check_role(member: &ClaimMemberV1) -> Result<(), BundleError> {
    if member.required {
        match member.role {
            MemberRoleV1::Preserve => {
                if member.scalar_report.assessment.expected_effect != ExpectedEffectV1::Invariant {
                    return Err(BundleError::RoleEffectMismatch("Preserve requires invariant"));
                }
            }
            MemberRoleV1::Change => {
                if !matches!(
                    member.scalar_report.assessment.expected_effect,
                    ExpectedEffectV1::NonInvariant | ExpectedEffectV1::Equivariant
                ) {
                    return Err(BundleError::RoleEffectMismatch("Change requires non_invariant or equivariant"));
                }
            }
            MemberRoleV1::Allowed | MemberRoleV1::Monitor => {
                return Err(BundleError::RoleEffectMismatch("Allowed/Monitor cannot be mandatory"));
            }
        }
    } else if matches!(member.role, MemberRoleV1::Preserve | MemberRoleV1::Change) {
        return Err(BundleError::RoleEffectMismatch("Preserve/Change obligations cannot be optional in v0.1"));
    }
    Ok(())
}

fn validate_family(
    bundle: &ClaimBundleV1,
    family: &FamilyAdjustmentReceiptV1,
    required_reports: &[&ClaimMemberV1],
    min_acquired_at: u64,
) -> Result<BTreeMap<String, (bool, String)>, BundleError> {
    if family.schema_version != FAMILY_SCHEMA {
        return Err(BundleError::InvalidFamilyReceipt("schema_version"));
    }
    for (value, field) in [
        (family.family_id.as_str(), "family_id"),
        (family.adjustment_profile_id.as_str(), "adjustment_profile_id"),
    ] {
        check_id(value, field).map_err(|_| BundleError::InvalidFamilyReceipt(field))?;
    }
    for (value, field) in [
        (family.canonical_task_query_sha256.as_str(), "canonical_task_query_sha256"),
        (family.source_scope_sha256.as_str(), "source_scope_sha256"),
        (family.family_definition_sha256.as_str(), "family_definition_sha256"),
        (family.adjustment_profile_sha256.as_str(), "adjustment_profile_sha256"),
        (family.sampling_design_receipt_sha256.as_str(), "sampling_design_receipt_sha256"),
        (family.verifier_authority_sha256.as_str(), "verifier_authority_sha256"),
        (family.verifier_receipt_sha256.as_str(), "verifier_receipt_sha256"),
    ] {
        check_digest(value, field).map_err(|_| BundleError::InvalidFamilyReceipt(field))?;
    }
    if family.bundle_id != bundle.bundle_id
        || family.canonical_task_query_sha256 != bundle.canonical_task_query_sha256
        || family.source_scope_sha256 != bundle.source_scope_sha256
    {
        return Err(BundleError::InvalidFamilyReceipt("bundle/query/source scope binding"));
    }
    if !family.familywise_alpha.is_finite()
        || !(0.0 < family.familywise_alpha && family.familywise_alpha < 1.0)
    {
        return Err(BundleError::InvalidFamilyAlpha);
    }
    if family.registered_at_unix_ms == 0 || family.registered_at_unix_ms >= min_acquired_at {
        return Err(BundleError::FamilyRegistrationAfterMeasurement);
    }

    let expected: BTreeSet<&str> = required_reports
        .iter()
        .map(|member| member.scalar_report.report_sha256.as_str())
        .collect();
    let mut actual = BTreeMap::new();
    for result in &family.member_results {
        check_digest(&result.scalar_report_sha256, "member.scalar_report_sha256")
            .map_err(|_| BundleError::InvalidFamilyReceipt("member report digest"))?;
        check_digest(&result.adjusted_decision_receipt_sha256, "member.adjusted_decision_receipt_sha256")
            .map_err(|_| BundleError::InvalidFamilyReceipt("member decision receipt digest"))?;
        if actual
            .insert(
                result.scalar_report_sha256.clone(),
                (
                    result.receipt_claimed_familywise_qualified,
                    result.adjusted_decision_receipt_sha256.clone(),
                ),
            )
            .is_some()
        {
            return Err(BundleError::InvalidFamilyReceipt("duplicate member result"));
        }
        let member = required_reports
            .iter()
            .find(|member| member.scalar_report.report_sha256 == result.scalar_report_sha256)
            .ok_or(BundleError::InvalidFamilyReceipt("unexpected member report"))?;
        if result.receipt_claimed_familywise_qualified
            && member.scalar_report.assessment.disposition != DispositionV1::Supported
        {
            return Err(BundleError::InvalidFamilyReceipt("family adjustment cannot promote a non-supported scalar report"));
        }
    }
    let actual_set: BTreeSet<&str> = actual.keys().map(String::as_str).collect();
    if expected != actual_set {
        return Err(BundleError::FamilyMemberSetMismatch);
    }
    Ok(actual)
}

fn logical_disposition(members: &[BundleMemberAssessmentV1]) -> BundleDispositionV1 {
    let mut invalid = false;
    let mut contradicted = false;
    let mut indeterminate = false;
    for member in members.iter().filter(|member| member.required) {
        match member.scalar_disposition {
            DispositionV1::Supported => {}
            DispositionV1::Invalid => invalid = true,
            DispositionV1::Contradicted => contradicted = true,
            DispositionV1::Ambiguous | DispositionV1::NotEstimable => {
                indeterminate = true;
            }
        }
    }
    if invalid {
        BundleDispositionV1::Invalid
    } else if contradicted {
        BundleDispositionV1::Contradicted
    } else if indeterminate {
        BundleDispositionV1::Indeterminate
    } else {
        BundleDispositionV1::Supported
    }
}

pub fn evaluate(bundle: &ClaimBundleV1) -> Result<BundleReportV1, BundleError> {
    if bundle.schema_version != CASE_SCHEMA {
        return Err(BundleError::InvalidSchema);
    }
    for (value, field) in [
        (bundle.bundle_id.as_str(), "bundle_id"),
    ] {
        check_id(value, field)?;
    }
    for (value, field) in [
        (bundle.canonical_task_query_sha256.as_str(), "canonical_task_query_sha256"),
        (bundle.source_scope_sha256.as_str(), "source_scope_sha256"),
        (bundle.source_audio_sha256.as_str(), "source_audio_sha256"),
        (bundle.output_audio_sha256.as_str(), "output_audio_sha256"),
    ] {
        check_digest(value, field)?;
    }
    if bundle.members.is_empty() {
        return Err(BundleError::EmptyRequiredSet);
    }

    let mut member_ids = BTreeSet::new();
    let mut property_ids = BTreeSet::new();
    let mut required_reports = Vec::new();
    let mut assessments = Vec::new();
    let mut min_acquired_at = u64::MAX;
    let mut allowed_count = 0_usize;
    let mut monitor_count = 0_usize;

    for member in &bundle.members {
        check_id(&member.member_id, "member_id")?;
        check_id(&member.property_id, "property_id")?;
        check_digest(
            &member.canonical_property_query_sha256,
            "member.canonical_property_query_sha256",
        )?;
        if !member_ids.insert(member.member_id.as_str()) {
            return Err(BundleError::DuplicateMember("member_id"));
        }
        if !property_ids.insert(member.property_id.as_str()) {
            return Err(BundleError::DuplicateMember("property_id"));
        }
        verify_scalar_report(&member.scalar_report)?;
        if member.scalar_report.assessment.property_id != member.property_id {
            return Err(BundleError::ScalarReportBindingMismatch("property_id"));
        }
        if member.scalar_report.assessment.canonical_query_sha256
            != member.canonical_property_query_sha256
        {
            return Err(BundleError::ScalarReportBindingMismatch(
                "canonical_property_query_sha256",
            ));
        }
        if member.scalar_report.assessment.source_audio_sha256 != bundle.source_audio_sha256 {
            return Err(BundleError::ScalarReportBindingMismatch("source_audio_sha256"));
        }
        if member.scalar_report.assessment.output_audio_sha256 != bundle.output_audio_sha256 {
            return Err(BundleError::ScalarReportBindingMismatch("output_audio_sha256"));
        }
        check_role(member)?;
        min_acquired_at = min_acquired_at.min(
            member.scalar_report.assessment.measurement_acquired_at_unix_ms,
        );
        if member.required {
            required_reports.push(member);
        }
        match member.role {
            MemberRoleV1::Allowed => allowed_count += 1,
            MemberRoleV1::Monitor => monitor_count += 1,
            MemberRoleV1::Preserve | MemberRoleV1::Change => {}
        }
        assessments.push(BundleMemberAssessmentV1 {
            member_id: member.member_id.clone(),
            property_id: member.property_id.clone(),
            canonical_property_query_sha256: member.canonical_property_query_sha256.clone(),
            role: member.role,
            required: member.required,
            scalar_report_sha256: member.scalar_report.report_sha256.clone(),
            scalar_disposition: member.scalar_report.assessment.disposition,
            expected_effect: member.scalar_report.assessment.expected_effect,
            receipt_claimed_familywise_qualified: None,
            adjusted_decision_receipt_sha256: None,
            measurement_acquired_at_unix_ms: member
                .scalar_report
                .assessment
                .measurement_acquired_at_unix_ms,
        });
    }
    if required_reports.is_empty() {
        return Err(BundleError::EmptyRequiredSet);
    }

    assessments.sort_by(|left, right| left.member_id.cmp(&right.member_id));
    let logical = logical_disposition(&assessments);
    let mut family_id = None;
    let mut family_definition_sha256 = None;
    let mut adjustment_profile_id = None;
    let mut adjustment_profile_sha256 = None;
    let mut familywise_alpha = None;
    let mut family_registered_at_unix_ms = None;
    let mut sampling_design_receipt_sha256 = None;
    let mut family_verifier_authority_sha256 = None;
    let mut family_adjustment_verifier_receipt_sha256 = None;
    let mut confirmation_status = match bundle.claim_mode {
        ClaimModeV1::Exploratory => ConfirmationStatusV1::ExploratoryOnly,
        ClaimModeV1::Confirmatory => ConfirmationStatusV1::ConfirmatoryBlocked,
    };

    if let Some(family) = &bundle.family_adjustment {
        let family_results = validate_family(bundle, family, &required_reports, min_acquired_at)?;
        for member in &mut assessments {
            if member.required {
                if let Some((qualified, receipt_sha256)) =
                    family_results.get(&member.scalar_report_sha256)
                {
                    member.receipt_claimed_familywise_qualified = Some(*qualified);
                    member.adjusted_decision_receipt_sha256 = Some(receipt_sha256.clone());
                }
            }
        }
        family_id = Some(family.family_id.clone());
        family_definition_sha256 = Some(family.family_definition_sha256.clone());
        adjustment_profile_id = Some(family.adjustment_profile_id.clone());
        adjustment_profile_sha256 = Some(family.adjustment_profile_sha256.clone());
        familywise_alpha = Some(family.familywise_alpha);
        family_registered_at_unix_ms = Some(family.registered_at_unix_ms);
        sampling_design_receipt_sha256 = Some(family.sampling_design_receipt_sha256.clone());
        family_verifier_authority_sha256 = Some(family.verifier_authority_sha256.clone());
        family_adjustment_verifier_receipt_sha256 = Some(family.verifier_receipt_sha256.clone());

        if bundle.claim_mode == ClaimModeV1::Confirmatory {
            let all_scalar_supported = assessments
                .iter()
                .filter(|member| member.required)
                .all(|member| member.scalar_disposition == DispositionV1::Supported);
            let all_familywise_supported = assessments
                .iter()
                .filter(|member| member.required)
                .all(|member| member.receipt_claimed_familywise_qualified == Some(true));
            if all_scalar_supported && all_familywise_supported {
                confirmation_status = ConfirmationStatusV1::ConfirmatoryReceiptBoundUnverified;
            }
        }
    }

    let required_member_count = assessments.iter().filter(|member| member.required).count();
    let supported_required_count = assessments
        .iter()
        .filter(|member| member.required && member.scalar_disposition == DispositionV1::Supported)
        .count();
    let contradicted_required_count = assessments
        .iter()
        .filter(|member| member.required && member.scalar_disposition == DispositionV1::Contradicted)
        .count();
    let indeterminate_required_count = assessments
        .iter()
        .filter(|member| {
            member.required
                && matches!(
                    member.scalar_disposition,
                    DispositionV1::Ambiguous | DispositionV1::NotEstimable
                )
        })
        .count();
    let invalid_required_count = assessments
        .iter()
        .filter(|member| {
            member.required && member.scalar_disposition == DispositionV1::Invalid
        })
        .count();

    let payload = BundleAssessmentPayloadV1 {
        schema_version: REPORT_SCHEMA.to_owned(),
        bundle_id: bundle.bundle_id.clone(),
        canonical_task_query_sha256: bundle.canonical_task_query_sha256.clone(),
        source_scope_sha256: bundle.source_scope_sha256.clone(),
        source_audio_sha256: bundle.source_audio_sha256.clone(),
        output_audio_sha256: bundle.output_audio_sha256.clone(),
        claim_mode: bundle.claim_mode,
        logical_disposition: logical,
        confirmation_status,
        member_count: assessments.len(),
        required_member_count,
        supported_required_count,
        contradicted_required_count,
        indeterminate_required_count,
        invalid_required_count,
        allowed_member_count: allowed_count,
        monitor_member_count: monitor_count,
        family_id,
        family_definition_sha256,
        adjustment_profile_id,
        adjustment_profile_sha256,
        familywise_alpha,
        family_registered_at_unix_ms,
        sampling_design_receipt_sha256,
        family_verifier_authority_sha256,
        family_adjustment_verifier_receipt_sha256,
        members: assessments,
        claim_boundary: "Logical support is the non-compensatory conjunction of required scalar reports. ConfirmatoryReceiptBoundUnverified means an exact, preregistered family-adjustment receipt is present; the receipt's external family-wise qualification claim is not authenticated here. This evaluator validates receipt bindings but does not calculate multiplicity correction, certify cluster independence, authenticate the external verifier, or establish universal musical equivalence.".to_owned(),
    };
    let serialized =
        serde_json::to_vec(&payload).map_err(|_| BundleError::JsonSerialization)?;
    Ok(BundleReportV1 {
        assessment: payload,
        report_sha256: sha256(&serialized),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use melothaea_property_effect_evaluator::{
        evaluate as evaluate_scalar, EvidenceAdequacyV1, PropertyEffectCaseV1, ReasonCodeV1,
    };

    fn scalar_case() -> PropertyEffectCaseV1 {
        serde_json::from_str(include_str!(
            "../../../benchmarks/mel/fixtures/mel-hear-022-pulse-rate-stay-v0-1.json"
        ))
        .expect("scalar known-answer fixture")
    }

    fn scalar_report(
        property_id: &str,
        expected_effect: ExpectedEffectV1,
        disposition_case: &str,
    ) -> EvaluationReportV1 {
        let mut case = scalar_case();
        case.case_id = format!("bundle-member-{property_id}");
        case.property_id = property_id.to_owned();
        case.intervention.target_property_id = property_id.to_owned();
        case.measurement.property_id = property_id.to_owned();
        case.unit = "normalized_property_delta".to_owned();
        case.measurement.unit = "normalized_property_delta".to_owned();
        case.expected_effect = expected_effect;
        case.intervention.declared_effect = expected_effect;

        match disposition_case {
            "supported_invariant" => {
                case.measurement.source_estimate = Some(0.0);
                case.measurement.output_estimate = Some(0.02);
                case.measurement.paired_delta_estimate = Some(0.02);
                case.measurement.confidence_interval_low = Some(-0.02);
                case.measurement.confidence_interval_high = Some(0.06);
                case.decision_rule.equivalence_margin = Some(0.10);
                case.decision_rule.expected_delta = None;
                case.decision_rule.equivariance_tolerance = None;
            }
            "contradicted_invariant" => {
                case.measurement.source_estimate = Some(0.0);
                case.measurement.output_estimate = Some(0.30);
                case.measurement.paired_delta_estimate = Some(0.30);
                case.measurement.confidence_interval_low = Some(0.20);
                case.measurement.confidence_interval_high = Some(0.40);
                case.decision_rule.equivalence_margin = Some(0.10);
                case.decision_rule.expected_delta = None;
                case.decision_rule.equivariance_tolerance = None;
            }
            "ambiguous_invariant" => {
                case.measurement.source_estimate = Some(0.0);
                case.measurement.output_estimate = Some(0.0);
                case.measurement.paired_delta_estimate = Some(0.0);
                case.measurement.confidence_interval_low = Some(-0.12);
                case.measurement.confidence_interval_high = Some(0.12);
                case.decision_rule.equivalence_margin = Some(0.10);
                case.decision_rule.expected_delta = None;
                case.decision_rule.equivariance_tolerance = None;
            }
            "supported_change" => {
                case.measurement.source_estimate = Some(0.0);
                case.measurement.output_estimate = Some(0.30);
                case.measurement.paired_delta_estimate = Some(0.30);
                case.measurement.confidence_interval_low = Some(0.20);
                case.measurement.confidence_interval_high = Some(0.40);
                case.decision_rule.equivalence_margin = Some(0.10);
                case.decision_rule.expected_delta = None;
                case.decision_rule.equivariance_tolerance = None;
            }
            "underpowered" => {
                case.measurement.evidence_adequacy = EvidenceAdequacyV1::Underpowered;
                case.measurement.source_estimate = None;
                case.measurement.output_estimate = None;
                case.measurement.paired_delta_estimate = None;
                case.measurement.confidence_interval_low = None;
                case.measurement.confidence_interval_high = None;
                case.measurement.confidence_level = None;
                case.measurement.effective_sample_size = None;
            }
            _ => panic!("unknown scalar test setup"),
        }
        evaluate_scalar(&case).expect("scalar report")
    }

    fn canonical_property_query(property: &str) -> String {
        match property {
            "chord_quality" => "6af7addc85935380ae5a60dd2406f3d4b4b2691a878e26640091f22bef264be0",
            "groove_ratio" => "5ace551a5e4359b33253213083d55a199f9a1182f9f4d2f3d681900912fa0034",
            "lead_timbre" => "1a155af951abd4c9793f897ae0d7ff5dd7e9231473182770e692bd51d8634846",
            "loudness_envelope" => "79e190b8983867d0a878859b8236eb8acb91086e1785e1d15bb13a801a00dd8e",
            _ => panic!("unknown fixture property"),
        }
        .to_owned()
    }

    fn bundle(members: Vec<ClaimMemberV1>, claim_mode: ClaimModeV1) -> ClaimBundleV1 {
        ClaimBundleV1 {
            schema_version: CASE_SCHEMA.to_owned(),
            bundle_id: "remix-contract-001".to_owned(),
            canonical_task_query_sha256: "0101010101010101010101010101010101010101010101010101010101010101".to_owned(),
            source_scope_sha256: "0202020202020202020202020202020202020202020202020202020202020202".to_owned(),
            source_audio_sha256: "4444444444444444444444444444444444444444444444444444444444444444".to_owned(),
            output_audio_sha256: "5555555555555555555555555555555555555555555555555555555555555555".to_owned(),
            claim_mode,
            members,
            family_adjustment: None,
        }
    }

    fn preserve_member(id: &str, property: &str, disposition_case: &str) -> ClaimMemberV1 {
        ClaimMemberV1 {
            member_id: id.to_owned(),
            property_id: property.to_owned(),
            canonical_property_query_sha256: canonical_property_query(property),
            role: MemberRoleV1::Preserve,
            required: true,
            scalar_report: scalar_report(property, ExpectedEffectV1::Invariant, disposition_case),
        }
    }

    fn change_member(id: &str, property: &str) -> ClaimMemberV1 {
        ClaimMemberV1 {
            member_id: id.to_owned(),
            property_id: property.to_owned(),
            canonical_property_query_sha256: canonical_property_query(property),
            role: MemberRoleV1::Change,
            required: true,
            scalar_report: scalar_report(property, ExpectedEffectV1::NonInvariant, "supported_change"),
        }
    }

    fn family_receipt(bundle: &ClaimBundleV1) -> FamilyAdjustmentReceiptV1 {
        let required: Vec<_> = bundle.members.iter().filter(|member| member.required).collect();
        let acquired = required.iter().map(|member| {
            member.scalar_report.assessment.measurement_acquired_at_unix_ms
        }).min().unwrap();
        FamilyAdjustmentReceiptV1 {
            schema_version: FAMILY_SCHEMA.to_owned(),
            family_id: "remix-primary-family-001".to_owned(),
            bundle_id: bundle.bundle_id.clone(),
            canonical_task_query_sha256: bundle.canonical_task_query_sha256.clone(),
            source_scope_sha256: bundle.source_scope_sha256.clone(),
            family_definition_sha256: "1111111111111111111111111111111111111111111111111111111111111111".to_owned(),
            adjustment_profile_id: "holm-fwer-v1".to_owned(),
            adjustment_profile_sha256: "2222222222222222222222222222222222222222222222222222222222222222".to_owned(),
            familywise_alpha: 0.05,
            registered_at_unix_ms: acquired - 1,
            sampling_design_receipt_sha256: "3333333333333333333333333333333333333333333333333333333333333333".to_owned(),
            verifier_authority_sha256: "6666666666666666666666666666666666666666666666666666666666666666".to_owned(),
            verifier_receipt_sha256: "7777777777777777777777777777777777777777777777777777777777777777".to_owned(),
            member_results: required.iter().map(|member| FamilyMemberResultV1 {
                scalar_report_sha256: member.scalar_report.report_sha256.clone(),
                adjusted_decision_receipt_sha256: "8888888888888888888888888888888888888888888888888888888888888888".to_owned(),
                receipt_claimed_familywise_qualified: true,
            }).collect(),
        }
    }

    #[test]
    fn all_required_preserve_and_change_obligations_must_pass() {
        let bundle = bundle(
            vec![
                preserve_member("p1", "chord_quality", "supported_invariant"),
                preserve_member("p2", "groove_ratio", "supported_invariant"),
                change_member("c1", "lead_timbre"),
            ],
            ClaimModeV1::Exploratory,
        );
        let report = evaluate(&bundle).unwrap();
        assert_eq!(report.assessment.logical_disposition, BundleDispositionV1::Supported);
        assert_eq!(report.assessment.confirmation_status, ConfirmationStatusV1::ExploratoryOnly);
        assert_eq!(report.assessment.required_member_count, 3);
    }

    #[test]
    fn one_required_contradiction_fails_the_entire_bundle_without_compensation() {
        let bundle = bundle(
            vec![
                preserve_member("p1", "chord_quality", "supported_invariant"),
                preserve_member("p2", "groove_ratio", "contradicted_invariant"),
                change_member("c1", "lead_timbre"),
            ],
            ClaimModeV1::Exploratory,
        );
        assert_eq!(evaluate(&bundle).unwrap().assessment.logical_disposition, BundleDispositionV1::Contradicted);
    }

    #[test]
    fn required_ambiguous_member_makes_bundle_indeterminate() {
        let bundle = bundle(
            vec![
                preserve_member("p1", "chord_quality", "supported_invariant"),
                preserve_member("p2", "groove_ratio", "ambiguous_invariant"),
            ],
            ClaimModeV1::Exploratory,
        );
        assert_eq!(evaluate(&bundle).unwrap().assessment.logical_disposition, BundleDispositionV1::Indeterminate);
    }

    #[test]
    fn required_not_estimable_member_makes_bundle_indeterminate() {
        let mut member = preserve_member("p1", "chord_quality", "supported_invariant");
        member.scalar_report = scalar_report("chord_quality", ExpectedEffectV1::Invariant, "underpowered");
        let bundle = bundle(vec![member], ClaimModeV1::Exploratory);
        assert_eq!(evaluate(&bundle).unwrap().assessment.logical_disposition, BundleDispositionV1::Indeterminate);
    }

    #[test]
    fn allowed_and_monitor_members_are_visible_but_do_not_gate_success() {
        let mut allowed = preserve_member("a1", "room_tone", "contradicted_invariant");
        allowed.role = MemberRoleV1::Allowed;
        allowed.required = false;
        let mut monitor = preserve_member("m1", "loudness", "ambiguous_invariant");
        monitor.role = MemberRoleV1::Monitor;
        monitor.required = false;
        let bundle = bundle(
            vec![
                preserve_member("p1", "chord_quality", "supported_invariant"),
                allowed,
                monitor,
            ],
            ClaimModeV1::Exploratory,
        );
        let report = evaluate(&bundle).unwrap();
        assert_eq!(report.assessment.logical_disposition, BundleDispositionV1::Supported);
        assert_eq!(report.assessment.allowed_member_count, 1);
        assert_eq!(report.assessment.monitor_member_count, 1);
    }

    #[test]
    fn preserve_role_cannot_point_to_non_invariant_report() {
        let mut member = preserve_member("p1", "chord_quality", "supported_invariant");
        member.scalar_report = scalar_report("chord_quality", ExpectedEffectV1::NonInvariant, "supported_change");
        let bundle = bundle(vec![member], ClaimModeV1::Exploratory);
        assert_eq!(evaluate(&bundle).unwrap_err(), BundleError::RoleEffectMismatch("Preserve requires invariant"));
    }

    #[test]
    fn change_role_cannot_point_to_invariant_report() {
        let member = preserve_member("p1", "chord_quality", "supported_invariant");
        let mut member = member;
        member.role = MemberRoleV1::Change;
        let bundle = bundle(vec![member], ClaimModeV1::Exploratory);
        assert_eq!(evaluate(&bundle).unwrap_err(), BundleError::RoleEffectMismatch("Change requires non_invariant or equivariant"));
    }

    #[test]
    fn scalar_report_payload_substitution_is_rejected_by_digest() {
        let mut bundle = bundle(vec![preserve_member("p1", "chord_quality", "supported_invariant")], ClaimModeV1::Exploratory);
        bundle.members[0].scalar_report.assessment.disposition = DispositionV1::Contradicted;
        assert_eq!(evaluate(&bundle).unwrap_err(), BundleError::ScalarReportDigestMismatch);
    }

    #[test]
    fn duplicate_member_ids_are_rejected() {
        let first = preserve_member("same", "chord_quality", "supported_invariant");
        let mut second = preserve_member("same", "groove_ratio", "supported_invariant");
        second.member_id = first.member_id.clone();
        let bundle = bundle(vec![first, second], ClaimModeV1::Exploratory);
        assert_eq!(evaluate(&bundle).unwrap_err(), BundleError::DuplicateMember("member_id"));
    }

    #[test]
    fn duplicate_property_ids_are_rejected_in_v0_1() {
        let bundle = bundle(
            vec![
                preserve_member("p1", "chord_quality", "supported_invariant"),
                preserve_member("p2", "chord_quality", "supported_invariant"),
            ],
            ClaimModeV1::Exploratory,
        );
        assert_eq!(evaluate(&bundle).unwrap_err(), BundleError::DuplicateMember("property_id"));
    }

    #[test]
    fn member_input_order_does_not_change_report_digest() {
        let first = vec![
            preserve_member("p1", "chord_quality", "supported_invariant"),
            change_member("c1", "lead_timbre"),
        ];
        let mut second = first.clone();
        second.reverse();
        let a = evaluate(&bundle(first, ClaimModeV1::Exploratory)).unwrap();
        let b = evaluate(&bundle(second, ClaimModeV1::Exploratory)).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn confirmatory_bundle_without_family_receipt_is_blocked() {
        let bundle = bundle(
            vec![preserve_member("p1", "chord_quality", "supported_invariant")],
            ClaimModeV1::Confirmatory,
        );
        let report = evaluate(&bundle).unwrap();
        assert_eq!(report.assessment.logical_disposition, BundleDispositionV1::Supported);
        assert_eq!(report.assessment.confirmation_status, ConfirmationStatusV1::ConfirmatoryBlocked);
    }

    #[test]
    fn exact_family_receipt_qualifies_all_supported_required_members() {
        let mut bundle = bundle(
            vec![
                preserve_member("p1", "chord_quality", "supported_invariant"),
                change_member("c1", "lead_timbre"),
            ],
            ClaimModeV1::Confirmatory,
        );
        bundle.family_adjustment = Some(family_receipt(&bundle));
        let report = evaluate(&bundle).unwrap();
        assert_eq!(
            report.assessment.confirmation_status,
            ConfirmationStatusV1::ConfirmatoryReceiptBoundUnverified
        );
        assert_eq!(report.assessment.familywise_alpha, Some(0.05));
        assert_eq!(report.assessment.adjustment_profile_id.as_deref(), Some("holm-fwer-v1"));
        assert_eq!(
            report.assessment.family_registered_at_unix_ms,
            Some(1_800_000_001_000 - 1)
        );
        assert_eq!(
            report.assessment.sampling_design_receipt_sha256.as_deref(),
            Some("3333333333333333333333333333333333333333333333333333333333333333")
        );
        assert_eq!(
            report.assessment.members[0].adjusted_decision_receipt_sha256.as_deref(),
            Some("8888888888888888888888888888888888888888888888888888888888888888")
        );
    }

    #[test]
    fn family_receipt_missing_a_required_report_is_rejected() {
        let mut bundle = bundle(
            vec![
                preserve_member("p1", "chord_quality", "supported_invariant"),
                change_member("c1", "lead_timbre"),
            ],
            ClaimModeV1::Confirmatory,
        );
        let mut family = family_receipt(&bundle);
        family.member_results.pop();
        bundle.family_adjustment = Some(family);
        assert_eq!(evaluate(&bundle).unwrap_err(), BundleError::FamilyMemberSetMismatch);
    }

    #[test]
    fn family_receipt_cannot_promote_ambiguous_scalar_report() {
        let mut bundle = bundle(
            vec![preserve_member("p1", "chord_quality", "ambiguous_invariant")],
            ClaimModeV1::Confirmatory,
        );
        let mut family = family_receipt(&bundle);
        family.member_results[0].receipt_claimed_familywise_qualified = true;
        bundle.family_adjustment = Some(family);
        assert_eq!(
            evaluate(&bundle).unwrap_err(),
            BundleError::InvalidFamilyReceipt("family adjustment cannot promote a non-supported scalar report")
        );
    }

    #[test]
    fn family_registration_after_measurement_is_rejected() {
        let mut bundle = bundle(
            vec![preserve_member("p1", "chord_quality", "supported_invariant")],
            ClaimModeV1::Confirmatory,
        );
        let mut family = family_receipt(&bundle);
        family.registered_at_unix_ms =
            bundle.members[0].scalar_report.assessment.measurement_acquired_at_unix_ms + 1;
        bundle.family_adjustment = Some(family);
        assert_eq!(evaluate(&bundle).unwrap_err(), BundleError::FamilyRegistrationAfterMeasurement);
    }

    #[test]
    fn family_registration_between_member_measurements_is_rejected() {
        let mut bundle = bundle(
            vec![
                preserve_member("p1", "chord_quality", "supported_invariant"),
                preserve_member("p2", "groove_ratio", "supported_invariant"),
            ],
            ClaimModeV1::Confirmatory,
        );
        bundle.members[0].scalar_report.assessment.measurement_acquired_at_unix_ms = 1_000;
        bundle.members[0].scalar_report.report_sha256 = {
            let payload = serde_json::to_vec(&bundle.members[0].scalar_report.assessment).unwrap();
            format!("{:x}", Sha256::digest(payload))
        };
        bundle.members[1].scalar_report.assessment.measurement_acquired_at_unix_ms = 3_000;
        bundle.members[1].scalar_report.report_sha256 = {
            let payload = serde_json::to_vec(&bundle.members[1].scalar_report.assessment).unwrap();
            format!("{:x}", Sha256::digest(payload))
        };
        let mut family = family_receipt(&bundle);
        family.registered_at_unix_ms = 2_000;
        bundle.family_adjustment = Some(family);
        assert_eq!(
            evaluate(&bundle).unwrap_err(),
            BundleError::FamilyRegistrationAfterMeasurement
        );
    }

    #[test]
    fn no_required_properties_is_rejected() {
        let mut member = preserve_member("a1", "chord_quality", "supported_invariant");
        member.required = false;
        member.role = MemberRoleV1::Allowed;
        let bundle = bundle(vec![member], ClaimModeV1::Exploratory);
        assert_eq!(evaluate(&bundle).unwrap_err(), BundleError::EmptyRequiredSet);
    }

    #[test]
    fn wrong_source_audio_is_rejected() {
        let mut bundle = bundle(
            vec![preserve_member("p1", "chord_quality", "supported_invariant")],
            ClaimModeV1::Exploratory,
        );
        bundle.source_audio_sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_owned();
        assert_eq!(evaluate(&bundle).unwrap_err(), BundleError::ScalarReportBindingMismatch("source_audio_sha256"));
    }

    #[test]
    fn confirmatory_family_must_match_bundle_query_and_scope() {
        let mut bundle = bundle(
            vec![preserve_member("p1", "chord_quality", "supported_invariant")],
            ClaimModeV1::Confirmatory,
        );
        let mut family = family_receipt(&bundle);
        family.source_scope_sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_owned();
        bundle.family_adjustment = Some(family);
        assert_eq!(
            evaluate(&bundle).unwrap_err(),
            BundleError::InvalidFamilyReceipt("bundle/query/source scope binding")
        );
    }

    #[test]
    fn invalid_required_member_makes_bundle_invalid() {
        let mut member = preserve_member("p1", "chord_quality", "supported_invariant");
        member.scalar_report.assessment.disposition = DispositionV1::Invalid;
        member.scalar_report.assessment.reason = ReasonCodeV1::EvidenceInvalid;
        // Update the report digest to model an internally consistent Invalid report.
        member.scalar_report.report_sha256 = {
            let payload = serde_json::to_vec(&member.scalar_report.assessment).unwrap();
            format!("{:x}", Sha256::digest(payload))
        };
        let bundle = bundle(vec![member], ClaimModeV1::Exploratory);
        assert_eq!(
            evaluate(&bundle).unwrap().assessment.logical_disposition,
            BundleDispositionV1::Invalid
        );
        let report = evaluate(&bundle).unwrap();
        assert_eq!(report.assessment.invalid_required_count, 1);
        assert_eq!(report.assessment.indeterminate_required_count, 0);
    }

    #[test]
    fn member_query_digest_must_match_scalar_report_query() {
        let mut member = preserve_member("p1", "chord_quality", "supported_invariant");
        member.canonical_property_query_sha256 =
            "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff".to_owned();
        let bundle = bundle(vec![member], ClaimModeV1::Exploratory);
        assert_eq!(
            evaluate(&bundle).unwrap_err(),
            BundleError::ScalarReportBindingMismatch("canonical_property_query_sha256")
        );
    }

    #[test]
    fn familywise_false_keeps_logical_support_but_blocks_confirmation() {
        let mut bundle = bundle(
            vec![preserve_member("p1", "chord_quality", "supported_invariant")],
            ClaimModeV1::Confirmatory,
        );
        let mut family = family_receipt(&bundle);
        family.member_results[0].receipt_claimed_familywise_qualified = false;
        bundle.family_adjustment = Some(family);
        let report = evaluate(&bundle).unwrap();
        assert_eq!(report.assessment.logical_disposition, BundleDispositionV1::Supported);
        assert_eq!(report.assessment.confirmation_status, ConfirmationStatusV1::ConfirmatoryBlocked);
    }

    #[test]
    fn report_digest_is_deterministic() {
        let bundle = bundle(
            vec![
                preserve_member("p1", "chord_quality", "supported_invariant"),
                change_member("c1", "lead_timbre"),
            ],
            ClaimModeV1::Exploratory,
        );
        assert_eq!(evaluate(&bundle).unwrap(), evaluate(&bundle).unwrap());
    }

    #[test]
    fn unknown_json_fields_reject_during_deserialization() {
        let mut value: serde_json::Value = serde_json::from_str("{}").unwrap();
        value["future_score_override"] = serde_json::Value::Bool(true);
        assert!(serde_json::from_value::<ClaimBundleV1>(value).is_err());
    }
}
