#![forbid(unsafe_code)]

//! Validate and summarize set-valued musical reference envelopes.
//!
//! This module treats annotation observations, admissible interpretations and
//! adjudication events as separate evidence objects. Annotator vote fractions
//! are not promoted to probabilities of physical truth.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

const MAX_ANNOTATIONS: usize = 100_000;
const MAX_SAFE_JSON_INTEGER: u64 = 9_007_199_254_740_991;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReferenceBundleV1 {
    pub schema_version: String,
    pub case: CaseV1,
    pub protocol: AnnotationProtocolV1,
    pub annotations: Vec<AnnotationV1>,
    pub reference_envelope: ReferenceEnvelopeV1,
    pub adjudications: Vec<AdjudicationV1>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CaseV1 {
    pub case_id: String,
    pub source_audio_sha256: String,
    pub source_master_lineage_sha256: String,
    pub sample_rate_hz: u32,
    pub channel_count: u16,
    pub sample_count: u64,
    pub rights_manifest_sha256: String,
    pub split: EvaluationSplitV1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvaluationSplitV1 {
    Train,
    Development,
    Test,
    LockedExternal,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnnotationProtocolV1 {
    pub protocol_id: String,
    pub protocol_version: String,
    pub ontology_manifest_sha256: String,
    pub instruction_manifest_sha256: String,
    pub toolchain_manifest_sha256: String,
    pub task_id: String,
    pub blinding: BlindingV1,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlindingV1 {
    pub model_predictions_visible: bool,
    pub other_annotations_visible: bool,
    pub synthetic_truth_visible: bool,
    pub system_identity_hidden: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnnotationV1 {
    pub annotation_id: String,
    pub annotator_id: String,
    pub qualification_manifest_sha256: String,
    pub protocol_id: String,
    pub protocol_version: String,
    pub case_id: String,
    pub source_audio_sha256: String,
    pub target_id: String,
    pub target_kind: TargetKindV1,
    pub disposition: ReferenceDispositionV1,
    #[serde(default)]
    pub interpretation_sha256: Option<String>,
    pub evidence_manifest_sha256: String,
    #[serde(default)]
    pub confidence: Option<f64>,
    #[serde(default)]
    pub support: Vec<SupportV1>,
    #[serde(default)]
    pub relation_assertion: Option<RelationAssertionV1>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetKindV1 {
    Component,
    Event,
    SourceRelation,
    EventRelation,
    MusicalProperty,
    Identifiability,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceDispositionV1 {
    Resolved,
    Ambiguous,
    NotEstimable,
    OutOfDomain,
    Missing,
    Invalid,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SupportV1 {
    pub start_sample: u64,
    pub end_sample: u64,
    #[serde(default)]
    pub low_frequency_hz: Option<f64>,
    #[serde(default)]
    pub high_frequency_hz: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RelationAssertionV1 {
    pub relation_kind: RelationKindV1,
    pub subject_id: String,
    pub object_id: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelationKindV1 {
    SourceContributesToComponent,
    ComponentParticipatesInEvent,
    SourceContributesToEvent,
    EventContinuesEvent,
    SameSourceAs,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReferenceEnvelopeV1 {
    pub envelope_id: String,
    pub envelope_version: u64,
    pub case_id: String,
    pub source_audio_sha256: String,
    pub protocol_id: String,
    pub protocol_version: String,
    #[serde(default)]
    pub predecessor_envelope_sha256: Option<String>,
    pub entries: Vec<ReferenceEntryV1>,
    pub envelope_manifest_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReferenceEntryV1 {
    pub target_id: String,
    pub target_kind: TargetKindV1,
    pub disposition: ReferenceDispositionV1,
    pub annotation_ids: Vec<String>,
    pub admissible_interpretation_sha256: Vec<String>,
    #[serde(default)]
    pub support_envelope: Vec<SupportV1>,
    pub revision: u64,
    #[serde(default)]
    pub adjudication_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdjudicationV1 {
    pub adjudication_id: String,
    pub target_id: String,
    pub adjudicator_id: String,
    pub prior_disposition: ReferenceDispositionV1,
    pub resulting_disposition: ReferenceDispositionV1,
    pub method: AdjudicationMethodV1,
    pub rationale_manifest_sha256: String,
    pub evidence_added_sha256: Vec<String>,
    pub policy_manifest_sha256: String,
    pub predecessor_envelope_sha256: String,
    pub resulting_envelope_sha256: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdjudicationMethodV1 {
    NewEvidence,
    PredeclaredRule,
    OntologyRevision,
    LabelReconciliationOnly,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReferenceError {
    InvalidSchema(&'static str),
    InvalidIdentifier(&'static str),
    InvalidDigest(&'static str),
    DuplicateIdentifier(&'static str),
    InvalidClock,
    SourceBindingMismatch,
    BlindingViolation,
    InvalidDisposition(&'static str),
    InvalidConfidence,
    InvalidSupport,
    SupportOutOfBounds,
    AnnotationReferenceMismatch,
    InterpretationSetMismatch,
    UnadjudicatedResolution,
    InvalidAdjudication,
    ResourceLimit,
}

impl fmt::Display for ReferenceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSchema(field) => write!(formatter, "invalid schema or identity: {field}"),
            Self::InvalidIdentifier(field) => write!(formatter, "{field} must not be empty"),
            Self::InvalidDigest(field) => write!(formatter, "{field} must be lowercase SHA-256"),
            Self::DuplicateIdentifier(field) => write!(formatter, "duplicate {field}"),
            Self::InvalidClock => write!(formatter, "sample clock must be positive and JSON-safe"),
            Self::SourceBindingMismatch => write!(formatter, "case, annotation and envelope source bindings differ"),
            Self::BlindingViolation => write!(formatter, "annotation protocol leaks predictions, peer annotations or synthetic truth"),
            Self::InvalidDisposition(field) => write!(formatter, "invalid interpretation/disposition relationship: {field}"),
            Self::InvalidConfidence => write!(formatter, "annotation confidence must be finite and within [0, 1]"),
            Self::InvalidSupport => write!(formatter, "annotation support interval or frequency bounds are invalid"),
            Self::SupportOutOfBounds => write!(formatter, "annotation support exceeds the source sample clock"),
            Self::AnnotationReferenceMismatch => write!(formatter, "reference entry points to an absent or differently scoped annotation"),
            Self::InterpretationSetMismatch => write!(formatter, "admissible interpretation set conflicts with retained annotations"),
            Self::UnadjudicatedResolution => write!(formatter, "ambiguous disagreement cannot become resolved without a qualifying adjudication"),
            Self::InvalidAdjudication => write!(formatter, "adjudication lineage or method is invalid"),
            Self::ResourceLimit => write!(formatter, "annotation or reference entry count exceeds its bound"),
        }
    }
}

impl Error for ReferenceError {}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ReferenceReportV1 {
    pub schema_version: String,
    pub case_id: String,
    pub source_audio_sha256: String,
    pub annotator_count: usize,
    pub annotation_count: usize,
    pub entry_count: usize,
    pub resolved_count: usize,
    pub ambiguous_count: usize,
    pub not_estimable_count: usize,
    pub out_of_domain_count: usize,
    pub missing_count: usize,
    pub invalid_count: usize,
    pub adjudication_count: usize,
    pub interpretation_count: usize,
    pub vote_fraction_is_physical_probability: bool,
    pub claim_boundary: String,
}

fn nonempty(value: &str, field: &'static str) -> Result<(), ReferenceError> {
    if value.trim().is_empty() {
        Err(ReferenceError::InvalidIdentifier(field))
    } else {
        Ok(())
    }
}

fn validate_digest(value: &str, field: &'static str) -> Result<(), ReferenceError> {
    if value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        Ok(())
    } else {
        Err(ReferenceError::InvalidDigest(field))
    }
}

fn unique<'a>(
    values: impl IntoIterator<Item = &'a str>,
    field: &'static str,
) -> Result<BTreeSet<&'a str>, ReferenceError> {
    let mut seen = BTreeSet::new();
    for value in values {
        nonempty(value, field)?;
        if !seen.insert(value) {
            return Err(ReferenceError::DuplicateIdentifier(field));
        }
    }
    Ok(seen)
}

fn validate_support(
    support: &[SupportV1],
    sample_count: u64,
    sample_rate_hz: u32,
) -> Result<(), ReferenceError> {
    for item in support {
        if item.start_sample >= item.end_sample {
            return Err(ReferenceError::InvalidSupport);
        }
        if item.end_sample > sample_count {
            return Err(ReferenceError::SupportOutOfBounds);
        }
        match (item.low_frequency_hz, item.high_frequency_hz) {
            (None, None) => {}
            (Some(low), Some(high))
                if low.is_finite()
                    && high.is_finite()
                    && low > 0.0
                    && high > low
                    && high <= f64::from(sample_rate_hz) / 2.0 => {}
            _ => return Err(ReferenceError::InvalidSupport),
        }
    }
    Ok(())
}

fn validate_annotation(
    annotation: &AnnotationV1,
    bundle: &ReferenceBundleV1,
) -> Result<(), ReferenceError> {
    nonempty(&annotation.annotation_id, "annotation_id")?;
    nonempty(&annotation.annotator_id, "annotator_id")?;
    nonempty(&annotation.target_id, "target_id")?;
    validate_digest(&annotation.qualification_manifest_sha256, "qualification_manifest_sha256")?;
    validate_digest(&annotation.evidence_manifest_sha256, "evidence_manifest_sha256")?;

    if annotation.protocol_id != bundle.protocol.protocol_id
        || annotation.protocol_version != bundle.protocol.protocol_version
        || annotation.case_id != bundle.case.case_id
        || annotation.source_audio_sha256 != bundle.case.source_audio_sha256
    {
        return Err(ReferenceError::SourceBindingMismatch);
    }

    match (annotation.disposition, annotation.interpretation_sha256.as_deref()) {
        (ReferenceDispositionV1::Resolved | ReferenceDispositionV1::Ambiguous, Some(digest)) => {
            validate_digest(digest, "interpretation_sha256")?;
        }
        (ReferenceDispositionV1::Resolved | ReferenceDispositionV1::Ambiguous, None) => {
            return Err(ReferenceError::InvalidDisposition("claim requires an interpretation digest"));
        }
        (_, Some(_)) => {
            return Err(ReferenceError::InvalidDisposition("non-claim disposition cannot carry an interpretation"));
        }
        _ => {}
    }

    if let Some(confidence) = annotation.confidence {
        if !confidence.is_finite() || !(0.0..=1.0).contains(&confidence) {
            return Err(ReferenceError::InvalidConfidence);
        }
    }
    validate_support(
        &annotation.support,
        bundle.case.sample_count,
        bundle.case.sample_rate_hz,
    )?;
    if let Some(relation) = &annotation.relation_assertion {
        nonempty(&relation.subject_id, "relation.subject_id")?;
        nonempty(&relation.object_id, "relation.object_id")?;
        if relation.subject_id == relation.object_id
            && relation.relation_kind != RelationKindV1::SameSourceAs
        {
            return Err(ReferenceError::InvalidIdentifier("relation endpoints"));
        }
    }
    Ok(())
}

fn validate_adjudication(
    item: &AdjudicationV1,
    envelope: &ReferenceEnvelopeV1,
) -> Result<(), ReferenceError> {
    nonempty(&item.adjudication_id, "adjudication_id")?;
    nonempty(&item.target_id, "adjudication.target_id")?;
    nonempty(&item.adjudicator_id, "adjudicator_id")?;
    for (digest, field) in [
        (&item.rationale_manifest_sha256, "rationale_manifest_sha256"),
        (&item.policy_manifest_sha256, "policy_manifest_sha256"),
        (&item.predecessor_envelope_sha256, "predecessor_envelope_sha256"),
        (&item.resulting_envelope_sha256, "resulting_envelope_sha256"),
    ] {
        validate_digest(digest, field)?;
    }
    for digest in &item.evidence_added_sha256 {
        validate_digest(digest, "evidence_added_sha256")?;
    }
    if item.resulting_envelope_sha256 != envelope.envelope_manifest_sha256
        || envelope.predecessor_envelope_sha256.as_deref()
            != Some(item.predecessor_envelope_sha256.as_str())
    {
        return Err(ReferenceError::InvalidAdjudication);
    }
    if item.prior_disposition == ReferenceDispositionV1::Ambiguous
        && item.resulting_disposition == ReferenceDispositionV1::Resolved
    {
        match item.method {
            AdjudicationMethodV1::NewEvidence if !item.evidence_added_sha256.is_empty() => {}
            AdjudicationMethodV1::PredeclaredRule | AdjudicationMethodV1::OntologyRevision => {}
            _ => return Err(ReferenceError::InvalidAdjudication),
        }
    }
    Ok(())
}

/// Validate provenance, independent annotation observations, reference sets
/// and append-only adjudication lineage. Vote fractions are never labelled as
/// probabilities of physical truth.
pub fn validate_reference_bundle(
    bundle: &ReferenceBundleV1,
) -> Result<ReferenceReportV1, ReferenceError> {
    if bundle.schema_version != "mel-hear-019-reference-envelope-v0.1" {
        return Err(ReferenceError::InvalidSchema("schema_version"));
    }
    if bundle.case.sample_rate_hz == 0
        || bundle.case.channel_count == 0
        || bundle.case.sample_count == 0
        || u64::from(bundle.case.sample_count as u32) > MAX_SAFE_JSON_INTEGER
        || bundle.case.sample_count > MAX_SAFE_JSON_INTEGER
    {
        return Err(ReferenceError::InvalidClock);
    }
    if bundle.annotations.len() > MAX_ANNOTATIONS
        || bundle.reference_envelope.entries.len() > MAX_ANNOTATIONS
        || bundle.adjudications.len() > MAX_ANNOTATIONS
    {
        return Err(ReferenceError::ResourceLimit);
    }

    nonempty(&bundle.case.case_id, "case_id")?;
    nonempty(&bundle.protocol.protocol_id, "protocol_id")?;
    nonempty(&bundle.protocol.protocol_version, "protocol_version")?;
    nonempty(&bundle.protocol.task_id, "task_id")?;
    for (digest, field) in [
        (&bundle.case.source_audio_sha256, "source_audio_sha256"),
        (&bundle.case.source_master_lineage_sha256, "source_master_lineage_sha256"),
        (&bundle.case.rights_manifest_sha256, "rights_manifest_sha256"),
        (&bundle.protocol.ontology_manifest_sha256, "ontology_manifest_sha256"),
        (&bundle.protocol.instruction_manifest_sha256, "instruction_manifest_sha256"),
        (&bundle.protocol.toolchain_manifest_sha256, "toolchain_manifest_sha256"),
        (&bundle.reference_envelope.source_audio_sha256, "envelope.source_audio_sha256"),
        (&bundle.reference_envelope.envelope_manifest_sha256, "envelope_manifest_sha256"),
    ] {
        validate_digest(digest, field)?;
    }

    if bundle.protocol.blinding.model_predictions_visible
        || bundle.protocol.blinding.other_annotations_visible
        || bundle.protocol.blinding.synthetic_truth_visible
        || !bundle.protocol.blinding.system_identity_hidden
    {
        return Err(ReferenceError::BlindingViolation);
    }

    let envelope = &bundle.reference_envelope;
    if envelope.case_id != bundle.case.case_id
        || envelope.source_audio_sha256 != bundle.case.source_audio_sha256
        || envelope.protocol_id != bundle.protocol.protocol_id
        || envelope.protocol_version != bundle.protocol.protocol_version
        || envelope.envelope_version == 0
    {
        return Err(ReferenceError::SourceBindingMismatch);
    }
    match (envelope.envelope_version, envelope.predecessor_envelope_sha256.as_deref()) {
        (1, None) => {}
        (1, Some(_)) | (_, None) => return Err(ReferenceError::InvalidAdjudication),
        (_, Some(digest)) => validate_digest(digest, "predecessor_envelope_sha256")?,
    }

    let annotation_ids = unique(
        bundle.annotations.iter().map(|item| item.annotation_id.as_str()),
        "annotation_id",
    )?;
    let mut annotators = BTreeSet::new();
    let mut by_target: BTreeMap<(&str, &TargetKindV1), Vec<&AnnotationV1>> = BTreeMap::new();
    for annotation in &bundle.annotations {
        validate_annotation(annotation, bundle)?;
        annotators.insert(annotation.annotator_id.as_str());
        by_target
            .entry((annotation.target_id.as_str(), &annotation.target_kind))
            .or_default()
            .push(annotation);
    }

    let mut envelope_targets = BTreeSet::new();
    let mut adjudication_ids = BTreeSet::new();
    for adjudication in &bundle.adjudications {
        if !adjudication_ids.insert(adjudication.adjudication_id.as_str()) {
            return Err(ReferenceError::DuplicateIdentifier("adjudication_id"));
        }
        validate_adjudication(adjudication, envelope)?;
    }

    let mut dispositions = BTreeMap::new();
    let mut total_interpretations = 0;
    let mut counts = BTreeMap::<ReferenceDispositionV1, usize>::new();

    for entry in &envelope.entries {
        nonempty(&entry.target_id, "entry.target_id")?;
        if entry.revision == 0 {
            return Err(ReferenceError::InvalidIdentifier("entry.revision"));
        }
        if !envelope_targets.insert((entry.target_id.as_str(), &entry.target_kind)) {
            return Err(ReferenceError::DuplicateIdentifier("reference target"));
        }
        unique(entry.annotation_ids.iter().map(String::as_str), "entry.annotation_id")?;
        unique(
            entry.admissible_interpretation_sha256.iter().map(String::as_str),
            "admissible_interpretation_sha256",
        )?;
        for digest in &entry.admissible_interpretation_sha256 {
            validate_digest(digest, "admissible_interpretation_sha256")?;
        }
        validate_support(
            &entry.support_envelope,
            bundle.case.sample_count,
            bundle.case.sample_rate_hz,
        )?;

        let observed = by_target
            .get(&(entry.target_id.as_str(), &entry.target_kind))
            .cloned()
            .unwrap_or_default();
        for annotation_id in &entry.annotation_ids {
            if !annotation_ids.contains(annotation_id.as_str())
                || !observed.iter().any(|annotation| annotation.annotation_id == *annotation_id)
            {
                return Err(ReferenceError::AnnotationReferenceMismatch);
            }
        }
        if entry.annotation_ids.len() != observed.len() {
            return Err(ReferenceError::AnnotationReferenceMismatch);
        }

        let observed_interpretations: BTreeSet<&str> = observed
            .iter()
            .filter_map(|annotation| annotation.interpretation_sha256.as_deref())
            .collect();
        let admissible: BTreeSet<&str> = entry
            .admissible_interpretation_sha256
            .iter()
            .map(String::as_str)
            .collect();

        match entry.disposition {
            ReferenceDispositionV1::Resolved => {
                if admissible.len() != 1 {
                    return Err(ReferenceError::InterpretationSetMismatch);
                }
                if observed_interpretations.len() > 1 && entry.adjudication_id.is_none() {
                    return Err(ReferenceError::UnadjudicatedResolution);
                }
                if !observed_interpretations.is_subset(&admissible)
                    && entry.adjudication_id.is_none()
                {
                    return Err(ReferenceError::InterpretationSetMismatch);
                }
            }
            ReferenceDispositionV1::Ambiguous => {
                if admissible.len() < 2 || observed_interpretations != admissible {
                    return Err(ReferenceError::InterpretationSetMismatch);
                }
            }
            ReferenceDispositionV1::NotEstimable | ReferenceDispositionV1::OutOfDomain => {
                if !admissible.is_empty() || !observed_interpretations.is_empty() {
                    return Err(ReferenceError::InvalidDisposition("non-estimable or out-of-domain entry carries interpretations"));
                }
            }
            ReferenceDispositionV1::Missing => {
                if !admissible.is_empty() || !observed.is_empty() || !entry.annotation_ids.is_empty() {
                    return Err(ReferenceError::InvalidDisposition("missing entry must have no annotations or interpretations"));
                }
            }
            ReferenceDispositionV1::Invalid => {
                if !admissible.is_empty() {
                    return Err(ReferenceError::InvalidDisposition("invalid entry cannot carry admissible interpretations"));
                }
            }
        }

        if let Some(adjudication_id) = &entry.adjudication_id {
            let adjudication = bundle
                .adjudications
                .iter()
                .find(|item| item.adjudication_id == *adjudication_id)
                .ok_or(ReferenceError::InvalidAdjudication)?;
            if adjudication.target_id != entry.target_id
                || adjudication.resulting_disposition != entry.disposition
            {
                return Err(ReferenceError::InvalidAdjudication);
            }
        }
        dispositions.insert(entry.target_id.as_str(), entry.disposition);
        *counts.entry(entry.disposition).or_default() += 1;
        total_interpretations += admissible.len();
    }

    if adjudication_ids.iter().any(|id| {
        !envelope.entries.iter().any(|entry| entry.adjudication_id.as_deref() == Some(id))
    }) {
        return Err(ReferenceError::InvalidAdjudication);
    }

    for annotation in &bundle.annotations {
        if !envelope_targets.contains(&(annotation.target_id.as_str(), &annotation.target_kind)) {
            return Err(ReferenceError::AnnotationReferenceMismatch);
        }
    }

    let _ = dispositions;
    Ok(ReferenceReportV1 {
        schema_version: "mel-hear-019-reference-report-v0.1".to_owned(),
        case_id: bundle.case.case_id.clone(),
        source_audio_sha256: bundle.case.source_audio_sha256.clone(),
        annotator_count: annotators.len(),
        annotation_count: bundle.annotations.len(),
        entry_count: envelope.entries.len(),
        resolved_count: *counts.get(&ReferenceDispositionV1::Resolved).unwrap_or(&0),
        ambiguous_count: *counts.get(&ReferenceDispositionV1::Ambiguous).unwrap_or(&0),
        not_estimable_count: *counts.get(&ReferenceDispositionV1::NotEstimable).unwrap_or(&0),
        out_of_domain_count: *counts.get(&ReferenceDispositionV1::OutOfDomain).unwrap_or(&0),
        missing_count: *counts.get(&ReferenceDispositionV1::Missing).unwrap_or(&0),
        invalid_count: *counts.get(&ReferenceDispositionV1::Invalid).unwrap_or(&0),
        adjudication_count: bundle.adjudications.len(),
        interpretation_count: total_interpretations,
        vote_fraction_is_physical_probability: false,
        claim_boundary: "The reference envelope records annotation and authorized evidence; raw annotator vote fractions are agreement statistics, not probabilities of physical truth.".to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn fixture() -> ReferenceBundleV1 {
        serde_json::from_str(include_str!(
            "../../../benchmarks/mel/fixtures/mel-hear-019-reference-envelope-synthetic-v0-1.json"
        ))
        .expect("reference fixture must deserialize")
    }

    fn digest(byte: u8) -> String {
        format!("{byte:02x}").repeat(32)
    }

    #[test]
    fn valid_fixture_preserves_all_dispositions() {
        let report = validate_reference_bundle(&fixture()).unwrap();
        assert_eq!(report.annotator_count, 3);
        assert_eq!(report.annotation_count, 5);
        assert_eq!(report.resolved_count, 1);
        assert_eq!(report.ambiguous_count, 1);
        assert_eq!(report.not_estimable_count, 1);
        assert_eq!(report.missing_count, 1);
        assert!(!report.vote_fraction_is_physical_probability);
    }

    #[test]
    fn missing_target_cannot_be_coerced_to_negative() {
        let mut bundle = fixture();
        let missing = bundle
            .reference_envelope
            .entries
            .iter_mut()
            .find(|entry| entry.disposition == ReferenceDispositionV1::Missing)
            .unwrap();
        missing.annotation_ids.push("ann-onset-01".to_owned());
        assert!(matches!(
            validate_reference_bundle(&bundle),
            Err(ReferenceError::InvalidDisposition(_))
                | Err(ReferenceError::AnnotationReferenceMismatch)
        ));
    }

    #[test]
    fn ambiguous_entry_requires_all_admissible_interpretations() {
        let mut bundle = fixture();
        let ambiguous = bundle
            .reference_envelope
            .entries
            .iter_mut()
            .find(|entry| entry.disposition == ReferenceDispositionV1::Ambiguous)
            .unwrap();
        ambiguous.admissible_interpretation_sha256.pop();
        assert_eq!(
            validate_reference_bundle(&bundle),
            Err(ReferenceError::InterpretationSetMismatch)
        );
    }

    #[test]
    fn ambiguous_disagreement_cannot_be_resolved_by_vote_alone() {
        let mut bundle = fixture();
        let entry = bundle
            .reference_envelope
            .entries
            .iter_mut()
            .find(|item| item.target_id == "source-association-01")
            .unwrap();
        entry.disposition = ReferenceDispositionV1::Resolved;
        entry.admissible_interpretation_sha256 = vec![digest(0xbb)];
        assert_eq!(
            validate_reference_bundle(&bundle),
            Err(ReferenceError::UnadjudicatedResolution)
        );
    }

    #[test]
    fn label_only_adjudication_cannot_resolve_ambiguity() {
        let mut bundle = fixture();
        bundle.reference_envelope.envelope_version = 2;
        bundle.reference_envelope.predecessor_envelope_sha256 = Some(digest(0xb1));
        bundle.reference_envelope.envelope_manifest_sha256 = digest(0xb2);
        bundle.reference_envelope.entries[1].disposition = ReferenceDispositionV1::Resolved;
        bundle.reference_envelope.entries[1].admissible_interpretation_sha256 = vec![digest(0xbb)];
        bundle.reference_envelope.entries[1].adjudication_id = Some("adj-01".to_owned());
        bundle.adjudications.push(AdjudicationV1 {
            adjudication_id: "adj-01".to_owned(),
            target_id: "source-association-01".to_owned(),
            adjudicator_id: "adjudicator_01".to_owned(),
            prior_disposition: ReferenceDispositionV1::Ambiguous,
            resulting_disposition: ReferenceDispositionV1::Resolved,
            method: AdjudicationMethodV1::LabelReconciliationOnly,
            rationale_manifest_sha256: digest(0xb3),
            evidence_added_sha256: Vec::new(),
            policy_manifest_sha256: digest(0xb4),
            predecessor_envelope_sha256: digest(0xb1),
            resulting_envelope_sha256: digest(0xb2),
        });
        assert_eq!(
            validate_reference_bundle(&bundle),
            Err(ReferenceError::InvalidAdjudication)
        );
    }

    #[test]
    fn new_evidence_adjudication_is_recorded_and_validated() {
        let mut bundle = fixture();
        bundle.reference_envelope.envelope_version = 2;
        bundle.reference_envelope.predecessor_envelope_sha256 = Some(digest(0xb1));
        bundle.reference_envelope.envelope_manifest_sha256 = digest(0xb2);
        bundle.reference_envelope.entries[1].disposition = ReferenceDispositionV1::Resolved;
        bundle.reference_envelope.entries[1].admissible_interpretation_sha256 = vec![digest(0xbb)];
        bundle.reference_envelope.entries[1].adjudication_id = Some("adj-01".to_owned());
        bundle.adjudications.push(AdjudicationV1 {
            adjudication_id: "adj-01".to_owned(),
            target_id: "source-association-01".to_owned(),
            adjudicator_id: "adjudicator_01".to_owned(),
            prior_disposition: ReferenceDispositionV1::Ambiguous,
            resulting_disposition: ReferenceDispositionV1::Resolved,
            method: AdjudicationMethodV1::NewEvidence,
            rationale_manifest_sha256: digest(0xb3),
            evidence_added_sha256: vec![digest(0xb5)],
            policy_manifest_sha256: digest(0xb4),
            predecessor_envelope_sha256: digest(0xb1),
            resulting_envelope_sha256: digest(0xb2),
        });
        let report = validate_reference_bundle(&bundle).unwrap();
        assert_eq!(report.adjudication_count, 1);
        assert_eq!(report.resolved_count, 2);
    }

    #[test]
    fn wrong_source_audio_binding_rejects() {
        let mut bundle = fixture();
        bundle.annotations[0].source_audio_sha256 = digest(0xef);
        assert_eq!(
            validate_reference_bundle(&bundle),
            Err(ReferenceError::SourceBindingMismatch)
        );
    }

    #[test]
    fn annotation_support_is_bound_to_source_clock() {
        let mut bundle = fixture();
        bundle.annotations[0].support[0].end_sample = bundle.case.sample_count + 1;
        assert_eq!(
            validate_reference_bundle(&bundle),
            Err(ReferenceError::SupportOutOfBounds)
        );
    }

    #[test]
    fn prediction_or_peer_label_visibility_rejects() {
        let mut bundle = fixture();
        bundle.protocol.blinding.other_annotations_visible = true;
        assert_eq!(
            validate_reference_bundle(&bundle),
            Err(ReferenceError::BlindingViolation)
        );
    }

    #[test]
    fn annotation_ids_must_be_unique() {
        let mut bundle = fixture();
        bundle.annotations[1].annotation_id = bundle.annotations[0].annotation_id.clone();
        assert_eq!(
            validate_reference_bundle(&bundle),
            Err(ReferenceError::DuplicateIdentifier("annotation_id"))
        );
    }

    #[test]
    fn unknown_fields_reject_during_deserialization() {
        let mut value: Value = serde_json::from_str(include_str!(
            "../../../benchmarks/mel/fixtures/mel-hear-019-reference-envelope-synthetic-v0-1.json"
        ))
        .unwrap();
        value["annotations"][0]["personal_email"] = Value::String("not-allowed".to_owned());
        assert!(serde_json::from_value::<ReferenceBundleV1>(value).is_err());
    }
}
