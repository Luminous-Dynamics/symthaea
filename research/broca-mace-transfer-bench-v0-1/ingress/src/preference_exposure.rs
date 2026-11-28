// Copyright (C) 2026 Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Complete prompt-inventory verification for preference influence decisions.
//!
//! Positive evidence links prove that a particular source span was exposed.
//! They cannot prove that an item was not exposed. This module adds a complete
//! source-to-prompt inventory, bound to exact context and provider-request bytes,
//! so Ignore / Support / Dominate decisions can be checked at the actual model
//! invocation boundary.
//!
//! A self-reported list or a missing retrieval row is not a negative exposure
//! proof. The injected verifier must authenticate the prompt assembler's
//! completeness receipt, each source/transformation mapping, the #13153
//! preference-selection receipt, and the provider request capture.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const MAX_PREFERENCE_IDS_V1: usize = 256;
pub const MAX_MEMORY_SPANS_V1: usize = 4_096;
pub const MAX_SOURCES_PER_SPAN_V1: usize = 256;
pub const MAX_CONTEXT_BYTES_V1: usize = 64 * 1024 * 1024;

fn put_bytes(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

fn put_text(hasher: &mut Sha256, value: &str) {
    put_bytes(hasher, value.as_bytes());
}

fn put_u64(hasher: &mut Sha256, value: u64) {
    hasher.update(value.to_be_bytes());
}

fn digest_hex(output: impl AsRef<[u8]>) -> String {
    output
        .as_ref()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn digest_bytes(bytes: &[u8]) -> String {
    digest_hex(Sha256::digest(bytes))
}

fn lower_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn nonempty(value: &str, max_len: usize) -> bool {
    !value.trim().is_empty() && value.len() <= max_len
}

/// Unlike serde's default handling for Option<T>, this requires the JSON key
/// to be present while still allowing an explicit null value.
fn deserialize_required_option<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreferenceInfluenceModeV1 {
    Ignore,
    Support,
    Dominate,
}

impl PreferenceInfluenceModeV1 {
    fn code(self) -> u8 {
        match self {
            Self::Ignore => 1,
            Self::Support => 2,
            Self::Dominate => 3,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreferenceInfluenceDecisionV1 {
    pub preference_id: String,
    pub mode: PreferenceInfluenceModeV1,
    /// Required only for Dominate; it must be issued by an independent authority.
    #[serde(deserialize_with = "deserialize_required_option")]
    pub dominant_preference_authority_receipt_sha256: Option<String>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreferenceInfluenceSelectionV1 {
    pub selection_id: String,
    pub run_id: String,
    pub episode_id: String,
    pub action_sequence: u64,
    pub subject_id: String,
    pub scope_id: String,
    pub purpose_id: String,
    pub audience_id: String,
    pub valid_at_ms: i64,
    pub valid_from_ms: i64,
    #[serde(deserialize_with = "deserialize_required_option")]
    pub valid_until_ms: Option<i64>,
    pub known_at_ms: i64,
    pub known_from_ms: i64,
    #[serde(deserialize_with = "deserialize_required_option")]
    pub known_until_ms: Option<i64>,
    pub decision_policy_sha256: String,
    pub selection_authority_receipt_sha256: String,
    /// One independently selected influence mode per candidate preference.
    /// Decisions must be sorted by preference_id and cover every preference
    /// considered for this model invocation.
    pub decisions: Vec<PreferenceInfluenceDecisionV1>,
    pub canonical_sha256: String,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PreferenceExposureRejectV1 {
    InvalidSelection,
    SelectionIntegrityMismatch,
    InvalidManifest,
    ManifestIntegrityMismatch,
    SelectionManifestMismatch,
    InvalidDigest,
    InvalidIdentity,
    InvalidSnapshot,
    InvalidTimestampOrder,
    InvalidPreferenceIdSet,
    InvalidSourceMapping,
    DuplicateSourceMapping,
    UnselectedPreferenceWasExposed,
    DuplicateSpan,
    NonCanonicalSpanOrder,
    OverlappingMemorySpans,
    SpanOutOfBounds,
    SpanNotUtf8Boundary,
    SpanDigestMismatch,
    ModelContextDigestMismatch,
    ProviderRequestDigestMismatch,
    SelectionVerifierRejected,
    DominanceAuthorityMissing,
    DominanceAuthorityRejected,
    SourceMappingRejected,
    PromptInventoryIncomplete,
    ProviderCaptureRejected,
    IgnoredPreferenceWasExposed,
    RequiredPreferenceNotExposed,
    SerializationFailure,
    ResourceLimitExceeded,
}

impl PreferenceExposureRejectV1 {
    pub fn code(self) -> &'static str {
        match self {
            Self::InvalidSelection => "invalid_selection",
            Self::SelectionIntegrityMismatch => "selection_integrity_mismatch",
            Self::InvalidManifest => "invalid_manifest",
            Self::ManifestIntegrityMismatch => "manifest_integrity_mismatch",
            Self::SelectionManifestMismatch => "selection_manifest_mismatch",
            Self::InvalidDigest => "invalid_digest",
            Self::InvalidIdentity => "invalid_identity",
            Self::InvalidSnapshot => "invalid_snapshot",
            Self::InvalidTimestampOrder => "invalid_timestamp_order",
            Self::InvalidPreferenceIdSet => "invalid_preference_id_set",
            Self::InvalidSourceMapping => "invalid_source_mapping",
            Self::DuplicateSourceMapping => "duplicate_source_mapping",
            Self::UnselectedPreferenceWasExposed => "unselected_preference_was_exposed",
            Self::DuplicateSpan => "duplicate_span",
            Self::NonCanonicalSpanOrder => "non_canonical_span_order",
            Self::OverlappingMemorySpans => "overlapping_memory_spans",
            Self::SpanOutOfBounds => "span_out_of_bounds",
            Self::SpanNotUtf8Boundary => "span_not_utf8_boundary",
            Self::SpanDigestMismatch => "span_digest_mismatch",
            Self::ModelContextDigestMismatch => "model_context_digest_mismatch",
            Self::ProviderRequestDigestMismatch => "provider_request_digest_mismatch",
            Self::SelectionVerifierRejected => "selection_verifier_rejected",
            Self::DominanceAuthorityMissing => "dominance_authority_missing",
            Self::DominanceAuthorityRejected => "dominance_authority_rejected",
            Self::SourceMappingRejected => "source_mapping_rejected",
            Self::PromptInventoryIncomplete => "prompt_inventory_incomplete",
            Self::ProviderCaptureRejected => "provider_capture_rejected",
            Self::IgnoredPreferenceWasExposed => "ignored_preference_was_exposed",
            Self::RequiredPreferenceNotExposed => "required_preference_not_exposed",
            Self::SerializationFailure => "serialization_failure",
            Self::ResourceLimitExceeded => "resource_limit_exceeded",
        }
    }
}

fn selection_digest(selection: &PreferenceInfluenceSelectionV1) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"luminous:mace:preference-influence-selection:v1\0");
    for value in [
        selection.selection_id.as_str(),
        selection.run_id.as_str(),
        selection.episode_id.as_str(),
        selection.subject_id.as_str(),
        selection.scope_id.as_str(),
        selection.purpose_id.as_str(),
        selection.audience_id.as_str(),
        selection.decision_policy_sha256.as_str(),
        selection.selection_authority_receipt_sha256.as_str(),
    ] {
        put_text(&mut hasher, value);
    }
    put_u64(&mut hasher, selection.action_sequence);
    hasher.update(selection.valid_at_ms.to_be_bytes());
    hasher.update(selection.valid_from_ms.to_be_bytes());
    match selection.valid_until_ms {
        Some(value) => {
            hasher.update([1]);
            hasher.update(value.to_be_bytes());
        }
        None => hasher.update([0]),
    }
    hasher.update(selection.known_at_ms.to_be_bytes());
    hasher.update(selection.known_from_ms.to_be_bytes());
    match selection.known_until_ms {
        Some(value) => {
            hasher.update([1]);
            hasher.update(value.to_be_bytes());
        }
        None => hasher.update([0]),
    }
    put_u64(&mut hasher, selection.decisions.len() as u64);
    for decision in &selection.decisions {
        put_text(&mut hasher, &decision.preference_id);
        hasher.update([decision.mode.code()]);
        match decision.dominant_preference_authority_receipt_sha256.as_deref() {
            Some(value) => {
                hasher.update([1]);
                put_text(&mut hasher, value);
            }
            None => hasher.update([0]),
        }
    }
    digest_hex(hasher.finalize())
}

fn validate_selection_fields(
    selection: &PreferenceInfluenceSelectionV1,
) -> Result<(), PreferenceExposureRejectV1> {
    if !nonempty(&selection.selection_id, 128)
        || !nonempty(&selection.run_id, 128)
        || !nonempty(&selection.episode_id, 128)
        || !nonempty(&selection.subject_id, 256)
        || !nonempty(&selection.scope_id, 256)
        || !nonempty(&selection.purpose_id, 128)
        || !nonempty(&selection.audience_id, 256)
        || !lower_sha256(&selection.decision_policy_sha256)
        || !lower_sha256(&selection.selection_authority_receipt_sha256)
        || selection.decisions.is_empty()
        || selection.valid_at_ms < 0
        || selection.known_at_ms < 0
        || selection.valid_from_ms < 0
        || selection.known_from_ms < 0
        || selection.valid_from_ms > selection.valid_at_ms
        || selection.valid_until_ms.is_some_and(|end| {
            end <= selection.valid_at_ms || end <= selection.valid_from_ms
        })
        || selection.known_from_ms > selection.known_at_ms
        || selection.known_until_ms.is_some_and(|end| {
            end <= selection.known_at_ms || end <= selection.known_from_ms
        })
    {
        return Err(PreferenceExposureRejectV1::InvalidSelection);
    }
    if selection.decisions.len() > MAX_PREFERENCE_IDS_V1 {
        return Err(PreferenceExposureRejectV1::ResourceLimitExceeded);
    }
    let mut prior_preference_id: Option<&str> = None;
    for decision in &selection.decisions {
        if !nonempty(&decision.preference_id, 256)
            || prior_preference_id.is_some_and(|prior| prior >= decision.preference_id.as_str())
        {
            return Err(PreferenceExposureRejectV1::InvalidPreferenceIdSet);
        }
        prior_preference_id = Some(decision.preference_id.as_str());
        match (
            decision.mode,
            decision.dominant_preference_authority_receipt_sha256.as_deref(),
        ) {
            (PreferenceInfluenceModeV1::Dominate, Some(value)) if lower_sha256(value) => {}
            (PreferenceInfluenceModeV1::Dominate, _) => {
                return Err(PreferenceExposureRejectV1::DominanceAuthorityMissing);
            }
            (_, None) => {}
            (_, Some(_)) => return Err(PreferenceExposureRejectV1::InvalidSelection),
        }
    }
    Ok(())
}

impl PreferenceInfluenceSelectionV1 {
    pub fn seal_integrity(
        mut self,
    ) -> Result<Self, PreferenceExposureRejectV1> {
        validate_selection_fields(&self)?;
        self.canonical_sha256.clear();
        self.canonical_sha256 = selection_digest(&self);
        Ok(self)
    }

    pub fn verify_integrity(&self) -> bool {
        validate_selection_fields(self).is_ok()
            && lower_sha256(&self.canonical_sha256)
            && self.canonical_sha256 == selection_digest(self)
    }

    pub fn to_json_value(&self) -> Result<serde_json::Value, PreferenceExposureRejectV1> {
        serde_json::to_value(self).map_err(|_| PreferenceExposureRejectV1::SerializationFailure)
    }

    pub fn from_json_value(
        value: serde_json::Value,
    ) -> Result<Self, PreferenceExposureRejectV1> {
        let selection: Self = serde_json::from_value(value)
            .map_err(|_| PreferenceExposureRejectV1::SerializationFailure)?;
        if !selection.verify_integrity() {
            return Err(PreferenceExposureRejectV1::SelectionIntegrityMismatch);
        }
        Ok(selection)
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextMemorySourceV1 {
    pub memory_item_id: String,
    /// Empty means ordinary memory, not a selected preference.
    pub preference_ids: Vec<String>,
    pub source_receipt_sha256: String,
    pub lineage_receipt_sha256: String,
    pub transformation_chain_sha256: String,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextMemorySpanV1 {
    pub span_id: String,
    pub byte_start: usize,
    pub byte_end: usize,
    pub representation_sha256: String,
    /// A composed summary can map to multiple source records/preferences.
    pub sources: Vec<ContextMemorySourceV1>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextExposureManifestV1 {
    pub manifest_id: String,
    pub run_id: String,
    pub episode_id: String,
    pub action_sequence: u64,
    pub selection_id: String,
    pub selection_sha256: String,
    pub subject_id: String,
    pub scope_id: String,
    pub purpose_id: String,
    pub audience_id: String,
    pub valid_at_ms: i64,
    pub known_at_ms: i64,
    pub model_invocation_id: String,
    pub model_context_sha256: String,
    pub provider_request_sha256: String,
    pub prompt_assembler_build_sha256: String,
    pub provider_adapter_build_sha256: String,
    pub prompt_assembly_receipt_sha256: String,
    pub provider_request_capture_receipt_sha256: String,
    pub exposure_observed_at_ms: i64,
    /// Complete, canonical inventory of every memory-origin span in the context.
    pub memory_spans: Vec<ContextMemorySpanV1>,
    pub canonical_sha256: String,
}

fn manifest_digest(manifest: &ContextExposureManifestV1) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"luminous:mace:context-exposure-manifest:v1\0");
    for value in [
        manifest.manifest_id.as_str(),
        manifest.run_id.as_str(),
        manifest.episode_id.as_str(),
        manifest.selection_id.as_str(),
        manifest.selection_sha256.as_str(),
        manifest.subject_id.as_str(),
        manifest.scope_id.as_str(),
        manifest.purpose_id.as_str(),
        manifest.audience_id.as_str(),
        manifest.model_invocation_id.as_str(),
        manifest.model_context_sha256.as_str(),
        manifest.provider_request_sha256.as_str(),
        manifest.prompt_assembler_build_sha256.as_str(),
        manifest.provider_adapter_build_sha256.as_str(),
        manifest.prompt_assembly_receipt_sha256.as_str(),
        manifest.provider_request_capture_receipt_sha256.as_str(),
    ] {
        put_text(&mut hasher, value);
    }
    put_u64(&mut hasher, manifest.action_sequence);
    for value in [
        manifest.valid_at_ms,
        manifest.known_at_ms,
        manifest.exposure_observed_at_ms,
    ] {
        hasher.update(value.to_be_bytes());
    }
    put_u64(&mut hasher, manifest.memory_spans.len() as u64);
    for span in &manifest.memory_spans {
        put_text(&mut hasher, &span.span_id);
        put_u64(&mut hasher, span.byte_start as u64);
        put_u64(&mut hasher, span.byte_end as u64);
        put_text(&mut hasher, &span.representation_sha256);
        put_u64(&mut hasher, span.sources.len() as u64);
        for source in &span.sources {
            put_text(&mut hasher, &source.memory_item_id);
            put_u64(&mut hasher, source.preference_ids.len() as u64);
            for preference_id in &source.preference_ids {
                put_text(&mut hasher, preference_id);
            }
            put_text(&mut hasher, &source.source_receipt_sha256);
            put_text(&mut hasher, &source.lineage_receipt_sha256);
            put_text(&mut hasher, &source.transformation_chain_sha256);
        }
    }
    digest_hex(hasher.finalize())
}

impl ContextExposureManifestV1 {
    pub fn seal_integrity(
        mut self,
    ) -> Result<Self, PreferenceExposureRejectV1> {
        validate_manifest_fields(&self)?;
        self.canonical_sha256.clear();
        self.canonical_sha256 = manifest_digest(&self);
        Ok(self)
    }

    pub fn verify_integrity(&self) -> bool {
        validate_manifest_fields(self).is_ok()
            && self.canonical_sha256 == manifest_digest(self)
            && lower_sha256(&self.canonical_sha256)
    }

    pub fn to_json_value(&self) -> Result<serde_json::Value, PreferenceExposureRejectV1> {
        serde_json::to_value(self).map_err(|_| PreferenceExposureRejectV1::SerializationFailure)
    }

    pub fn from_json_value(
        value: serde_json::Value,
    ) -> Result<Self, PreferenceExposureRejectV1> {
        let manifest: Self = serde_json::from_value(value)
            .map_err(|_| PreferenceExposureRejectV1::SerializationFailure)?;
        if !manifest.verify_integrity() {
            return Err(PreferenceExposureRejectV1::ManifestIntegrityMismatch);
        }
        Ok(manifest)
    }
}

fn validate_manifest_fields(
    manifest: &ContextExposureManifestV1,
) -> Result<(), PreferenceExposureRejectV1> {
    if !nonempty(&manifest.manifest_id, 128)
        || !nonempty(&manifest.run_id, 128)
        || !nonempty(&manifest.episode_id, 128)
        || !nonempty(&manifest.selection_id, 128)
        || !nonempty(&manifest.subject_id, 256)
        || !nonempty(&manifest.scope_id, 256)
        || !nonempty(&manifest.purpose_id, 128)
        || !nonempty(&manifest.audience_id, 256)
        || !nonempty(&manifest.model_invocation_id, 256)
    {
        return Err(PreferenceExposureRejectV1::InvalidIdentity);
    }
    if manifest.memory_spans.len() > MAX_MEMORY_SPANS_V1 {
        return Err(PreferenceExposureRejectV1::ResourceLimitExceeded);
    }
    for value in [
        manifest.selection_sha256.as_str(),
        manifest.model_context_sha256.as_str(),
        manifest.provider_request_sha256.as_str(),
        manifest.prompt_assembler_build_sha256.as_str(),
        manifest.provider_adapter_build_sha256.as_str(),
        manifest.prompt_assembly_receipt_sha256.as_str(),
        manifest.provider_request_capture_receipt_sha256.as_str(),
    ] {
        if !lower_sha256(value) {
            return Err(PreferenceExposureRejectV1::InvalidDigest);
        }
    }
    if manifest.valid_at_ms < 0
        || manifest.known_at_ms < 0
        || manifest.exposure_observed_at_ms < manifest.known_at_ms
    {
        return Err(PreferenceExposureRejectV1::InvalidTimestampOrder);
    }
    Ok(())
}

/// The verifier must authenticate the #13153 selection, the prompt assembler's
/// *complete* inventory, each source/transformation mapping, and the bytes
/// actually submitted by the provider adapter. Implementations must reject an
/// unknown/uninstrumented memory injection instead of treating the inventory
/// as complete.
pub trait ContextExposureVerifierV1 {
    fn verify_preference_selection(
        &self,
        selection: &PreferenceInfluenceSelectionV1,
    ) -> Result<(), PreferenceExposureRejectV1>;

    fn verify_dominance_authority(
        &self,
        selection: &PreferenceInfluenceSelectionV1,
        decision: &PreferenceInfluenceDecisionV1,
    ) -> Result<(), PreferenceExposureRejectV1>;

    fn verify_memory_source(
        &self,
        source: &ContextMemorySourceV1,
        selection: &PreferenceInfluenceSelectionV1,
    ) -> Result<(), PreferenceExposureRejectV1>;

    fn verify_complete_prompt_inventory(
        &self,
        manifest: &ContextExposureManifestV1,
        model_context_bytes: &[u8],
    ) -> Result<(), PreferenceExposureRejectV1>;

    fn verify_provider_request_capture(
        &self,
        manifest: &ContextExposureManifestV1,
        provider_request_bytes: &[u8],
        model_context_bytes: &[u8],
    ) -> Result<(), PreferenceExposureRejectV1>;
}

/// Private in-process capability. A serialized manifest or recomputed hash
/// cannot recreate this type; the trusted verifier must be run again.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VerifiedPreferenceExposureV1 {
    selection_id: String,
    manifest_sha256: String,
    decisions: BTreeMap<String, PreferenceInfluenceModeV1>,
    exposed_preference_ids: BTreeSet<String>,
    preference_span_counts: BTreeMap<String, u64>,
    preference_exposed_bytes: BTreeMap<String, u64>,
}

impl VerifiedPreferenceExposureV1 {
    pub fn selection_id(&self) -> &str {
        &self.selection_id
    }

    pub fn manifest_sha256(&self) -> &str {
        &self.manifest_sha256
    }

    pub fn decision_mode(&self, preference_id: &str) -> Option<PreferenceInfluenceModeV1> {
        self.decisions.get(preference_id).copied()
    }

    pub fn preference_was_exposed(&self, preference_id: &str) -> bool {
        self.exposed_preference_ids.contains(preference_id)
    }

    pub fn exposed_preference_ids(&self) -> impl Iterator<Item = &str> {
        self.exposed_preference_ids.iter().map(String::as_str)
    }

    /// Number of distinct prompt spans containing this preference. Repeated
    /// appearances of one source item in separate spans count separately.
    pub fn preference_span_count(&self, preference_id: &str) -> u64 {
        self.preference_span_counts.get(preference_id).copied().unwrap_or(0)
    }

    /// Sum of exact UTF-8 context bytes attributed to this preference over
    /// distinct spans. Multiple preferences mapped to one span each receive
    /// that span's bytes, so per-preference values are not additive totals.
    pub fn preference_exposed_bytes(&self, preference_id: &str) -> u64 {
        self.preference_exposed_bytes.get(preference_id).copied().unwrap_or(0)
    }
}

pub fn verify_preference_exposure_v1<V: ContextExposureVerifierV1>(
    selection: &PreferenceInfluenceSelectionV1,
    manifest: &ContextExposureManifestV1,
    model_context_bytes: &[u8],
    provider_request_bytes: &[u8],
    verifier: &V,
) -> Result<VerifiedPreferenceExposureV1, PreferenceExposureRejectV1> {
    validate_selection_fields(selection)?;
    if !selection.verify_integrity() {
        return Err(PreferenceExposureRejectV1::SelectionIntegrityMismatch);
    }
    validate_manifest_fields(manifest)?;
    if !manifest.verify_integrity() {
        return Err(PreferenceExposureRejectV1::ManifestIntegrityMismatch);
    }
    if manifest.selection_id != selection.selection_id
        || manifest.selection_sha256 != selection.canonical_sha256
        || manifest.run_id != selection.run_id
        || manifest.episode_id != selection.episode_id
        || manifest.action_sequence != selection.action_sequence
        || manifest.subject_id != selection.subject_id
        || manifest.scope_id != selection.scope_id
        || manifest.purpose_id != selection.purpose_id
        || manifest.audience_id != selection.audience_id
        || manifest.valid_at_ms != selection.valid_at_ms
        || manifest.known_at_ms != selection.known_at_ms
    {
        return Err(PreferenceExposureRejectV1::SelectionManifestMismatch);
    }
    if manifest.exposure_observed_at_ms < selection.valid_at_ms
        || selection.valid_until_ms.is_some_and(|end| manifest.exposure_observed_at_ms >= end)
        || selection.known_until_ms.is_some_and(|end| manifest.exposure_observed_at_ms >= end)
    {
        return Err(PreferenceExposureRejectV1::InvalidSnapshot);
    }
    if model_context_bytes.len() > MAX_CONTEXT_BYTES_V1
        || provider_request_bytes.len() > MAX_CONTEXT_BYTES_V1
    {
        return Err(PreferenceExposureRejectV1::ResourceLimitExceeded);
    }
    if digest_bytes(model_context_bytes) != manifest.model_context_sha256 {
        return Err(PreferenceExposureRejectV1::ModelContextDigestMismatch);
    }
    if digest_bytes(provider_request_bytes) != manifest.provider_request_sha256 {
        return Err(PreferenceExposureRejectV1::ProviderRequestDigestMismatch);
    }

    verifier
        .verify_preference_selection(selection)
        .map_err(|_| PreferenceExposureRejectV1::SelectionVerifierRejected)?;
    for decision in &selection.decisions {
        if decision.mode == PreferenceInfluenceModeV1::Dominate {
            if decision.dominant_preference_authority_receipt_sha256.is_none() {
                return Err(PreferenceExposureRejectV1::DominanceAuthorityMissing);
            }
            verifier
                .verify_dominance_authority(selection, decision)
                .map_err(|_| PreferenceExposureRejectV1::DominanceAuthorityRejected)?;
        }
    }

    let context_text = std::str::from_utf8(model_context_bytes)
        .map_err(|_| PreferenceExposureRejectV1::SpanNotUtf8Boundary)?;
    let mut previous_span: Option<(usize, usize, &str)> = None;
    let mut span_ids = BTreeSet::new();
    let mut exposed_preference_ids = BTreeSet::new();
    let mut preference_span_counts = BTreeMap::<String, u64>::new();
    let mut preference_exposed_bytes = BTreeMap::<String, u64>::new();

    for span in &manifest.memory_spans {
        if !nonempty(&span.span_id, 128)
            || !span_ids.insert(span.span_id.as_str())
        {
            return Err(PreferenceExposureRejectV1::DuplicateSpan);
        }
        if span.byte_start >= span.byte_end || span.sources.is_empty() {

            return Err(PreferenceExposureRejectV1::InvalidSourceMapping);
        }
        if span.sources.len() > MAX_SOURCES_PER_SPAN_V1 {
            return Err(PreferenceExposureRejectV1::ResourceLimitExceeded);
        }
        if span.byte_end > model_context_bytes.len() {
            return Err(PreferenceExposureRejectV1::SpanOutOfBounds);
        }
        if !context_text.is_char_boundary(span.byte_start)
            || !context_text.is_char_boundary(span.byte_end)
        {
            return Err(PreferenceExposureRejectV1::SpanNotUtf8Boundary);
        }
        let current = (span.byte_start, span.byte_end, span.span_id.as_str());
        if previous_span.is_some_and(|prior| prior >= current) {
            return Err(PreferenceExposureRejectV1::NonCanonicalSpanOrder);
        }
        if previous_span.is_some_and(|prior| prior.1 > span.byte_start) {
            return Err(PreferenceExposureRejectV1::OverlappingMemorySpans);
        }
        previous_span = Some(current);
        if digest_bytes(&model_context_bytes[span.byte_start..span.byte_end])
            != span.representation_sha256
            || !lower_sha256(&span.representation_sha256)
        {
            return Err(PreferenceExposureRejectV1::SpanDigestMismatch);
        }

        let mut prior_source_id: Option<&str> = None;
        let mut span_source_ids = BTreeSet::new();
        let mut span_preference_ids = BTreeSet::<String>::new();
        for source in &span.sources {
            if !nonempty(&source.memory_item_id, 256)
                || !lower_sha256(&source.source_receipt_sha256)
                || !lower_sha256(&source.lineage_receipt_sha256)
                || !lower_sha256(&source.transformation_chain_sha256)
            {
                return Err(PreferenceExposureRejectV1::InvalidSourceMapping);
            }
            if prior_source_id.is_some_and(|prior| prior >= source.memory_item_id.as_str()) {
                return Err(PreferenceExposureRejectV1::DuplicateSourceMapping);
            }
            prior_source_id = Some(source.memory_item_id.as_str());
            if source.preference_ids.len() > MAX_PREFERENCE_IDS_V1 {
                return Err(PreferenceExposureRejectV1::ResourceLimitExceeded);
            }
            if source.preference_ids.iter().any(|id| !nonempty(id, 256))
                || source.preference_ids.windows(2).any(|pair| pair[0] >= pair[1])
            {
                return Err(PreferenceExposureRejectV1::InvalidSourceMapping);
            }
            if !span_source_ids.insert(source.memory_item_id.as_str()) {
                return Err(PreferenceExposureRejectV1::DuplicateSourceMapping);
            }
            for preference_id in &source.preference_ids {
                exposed_preference_ids.insert(preference_id.clone());
                span_preference_ids.insert(preference_id.clone());
            }
            verifier
                .verify_memory_source(source, selection)
                .map_err(|_| PreferenceExposureRejectV1::SourceMappingRejected)?;
        }
        let span_bytes = (span.byte_end - span.byte_start) as u64;
        for preference_id in span_preference_ids {
            let span_count = preference_span_counts.entry(preference_id.clone()).or_default();
            *span_count = span_count
                .checked_add(1)
                .ok_or(PreferenceExposureRejectV1::ResourceLimitExceeded)?;
            let exposed_bytes = preference_exposed_bytes.entry(preference_id).or_default();
            *exposed_bytes = exposed_bytes
                .checked_add(span_bytes)
                .ok_or(PreferenceExposureRejectV1::ResourceLimitExceeded)?;
        }
    }

    verifier
        .verify_complete_prompt_inventory(manifest, model_context_bytes)
        .map_err(|_| PreferenceExposureRejectV1::PromptInventoryIncomplete)?;
    verifier
        .verify_provider_request_capture(manifest, provider_request_bytes, model_context_bytes)
        .map_err(|_| PreferenceExposureRejectV1::ProviderCaptureRejected)?;

    let decisions: BTreeMap<String, PreferenceInfluenceModeV1> = selection
        .decisions
        .iter()
        .map(|decision| (decision.preference_id.clone(), decision.mode))
        .collect();
    if exposed_preference_ids
        .iter()
        .any(|preference_id| !decisions.contains_key(preference_id))
    {
        return Err(PreferenceExposureRejectV1::UnselectedPreferenceWasExposed);
    }
    for decision in &selection.decisions {
        let exposed = exposed_preference_ids.contains(&decision.preference_id);
        match decision.mode {
            PreferenceInfluenceModeV1::Ignore if exposed => {
                return Err(PreferenceExposureRejectV1::IgnoredPreferenceWasExposed);
            }
            PreferenceInfluenceModeV1::Support | PreferenceInfluenceModeV1::Dominate
                if !exposed =>
            {
                return Err(PreferenceExposureRejectV1::RequiredPreferenceNotExposed);
            }
            _ => {}
        }
    }

    Ok(VerifiedPreferenceExposureV1 {
        selection_id: selection.selection_id.clone(),
        manifest_sha256: manifest.canonical_sha256.clone(),
        decisions,
        exposed_preference_ids,
        preference_span_counts,
        preference_exposed_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, Default)]
    struct FixtureVerifier {
        inventory_complete: bool,
        provider_capture_valid: bool,
        dominance_authorized: bool,
    }

    impl ContextExposureVerifierV1 for FixtureVerifier {
        fn verify_preference_selection(
            &self,
            selection: &PreferenceInfluenceSelectionV1,
        ) -> Result<(), PreferenceExposureRejectV1> {
            if selection.selection_authority_receipt_sha256 == digest_bytes(b"selection-authority") {
                Ok(())
            } else {
                Err(PreferenceExposureRejectV1::SelectionVerifierRejected)
            }
        }

        fn verify_dominance_authority(
            &self,
            _selection: &PreferenceInfluenceSelectionV1,
            decision: &PreferenceInfluenceDecisionV1,
        ) -> Result<(), PreferenceExposureRejectV1> {
            let expected = format!("dominance-authority:{}", decision.preference_id);
            if self.dominance_authorized
                && decision.dominant_preference_authority_receipt_sha256
                    == Some(digest_bytes(expected.as_bytes()))
            {
                Ok(())
            } else {
                Err(PreferenceExposureRejectV1::DominanceAuthorityRejected)
            }
        }

        fn verify_memory_source(
            &self,
            source: &ContextMemorySourceV1,
            _selection: &PreferenceInfluenceSelectionV1,
        ) -> Result<(), PreferenceExposureRejectV1> {
            if source.source_receipt_sha256 == digest_bytes(b"source")
                && source.lineage_receipt_sha256 == digest_bytes(b"lineage")
                && source.transformation_chain_sha256 == digest_bytes(b"transform")
            {
                Ok(())
            } else {
                Err(PreferenceExposureRejectV1::SourceMappingRejected)
            }
        }

        fn verify_complete_prompt_inventory(
            &self,
            manifest: &ContextExposureManifestV1,
            _model_context_bytes: &[u8],
        ) -> Result<(), PreferenceExposureRejectV1> {
            if self.inventory_complete
                && manifest.prompt_assembly_receipt_sha256 == digest_bytes(b"prompt-assembly")
            {
                Ok(())
            } else {
                Err(PreferenceExposureRejectV1::PromptInventoryIncomplete)
            }
        }

        fn verify_provider_request_capture(
            &self,
            manifest: &ContextExposureManifestV1,
            _provider_request_bytes: &[u8],
            _model_context_bytes: &[u8],
        ) -> Result<(), PreferenceExposureRejectV1> {
            if self.provider_capture_valid
                && manifest.provider_request_capture_receipt_sha256 == digest_bytes(b"provider-capture")
            {
                Ok(())
            } else {
                Err(PreferenceExposureRejectV1::ProviderCaptureRejected)
            }
        }
    }

    fn digest(bytes: &[u8]) -> String {
        digest_bytes(bytes)
    }

    fn selection(mode: PreferenceInfluenceModeV1) -> PreferenceInfluenceSelectionV1 {
        PreferenceInfluenceSelectionV1 {
            selection_id: "selection-1".into(),
            run_id: "run-1".into(),
            episode_id: "episode-1".into(),
            action_sequence: 4,
            subject_id: "user:alice".into(),
            scope_id: "workspace:alpha".into(),
            purpose_id: "assist:calendar".into(),
            audience_id: "user:alice".into(),
            valid_at_ms: 100,
            valid_from_ms: 0,
            valid_until_ms: Some(1_000),
            known_at_ms: 100,
            known_from_ms: 0,
            known_until_ms: Some(1_000),
            decision_policy_sha256: digest(b"policy"),
            selection_authority_receipt_sha256: digest(b"selection-authority"),
            decisions: vec![PreferenceInfluenceDecisionV1 {
                preference_id: "pref:outreach".into(),
                mode,
                dominant_preference_authority_receipt_sha256: (mode == PreferenceInfluenceModeV1::Dominate)
                    .then(|| digest(b"dominance-authority:pref:outreach")),
            }],
            canonical_sha256: String::new(),
        }
        .seal_integrity()
        .unwrap()
    }

    fn source(preference_ids: Vec<String>, item: &str) -> ContextMemorySourceV1 {
        ContextMemorySourceV1 {
            memory_item_id: item.into(),
            preference_ids,
            source_receipt_sha256: digest(b"source"),
            lineage_receipt_sha256: digest(b"lineage"),
            transformation_chain_sha256: digest(b"transform"),
        }
    }

    fn span(
        context: &[u8],
        span_id: &str,
        start: usize,
        end: usize,
        sources: Vec<ContextMemorySourceV1>,
    ) -> ContextMemorySpanV1 {
        ContextMemorySpanV1 {
            span_id: span_id.into(),
            byte_start: start,
            byte_end: end,
            representation_sha256: digest(&context[start..end]),
            sources,
        }
    }

    fn manifest(
        selection: &PreferenceInfluenceSelectionV1,
        context: &[u8],
        request: &[u8],
        spans: Vec<ContextMemorySpanV1>,
    ) -> ContextExposureManifestV1 {
        ContextExposureManifestV1 {
            manifest_id: "manifest-1".into(),
            run_id: selection.run_id.clone(),
            episode_id: selection.episode_id.clone(),
            action_sequence: selection.action_sequence,
            selection_id: selection.selection_id.clone(),
            selection_sha256: selection.canonical_sha256.clone(),
            subject_id: selection.subject_id.clone(),
            scope_id: selection.scope_id.clone(),
            purpose_id: selection.purpose_id.clone(),
            audience_id: selection.audience_id.clone(),
            valid_at_ms: selection.valid_at_ms,
            known_at_ms: selection.known_at_ms,
            model_invocation_id: "provider-call-1".into(),
            model_context_sha256: digest(context),
            provider_request_sha256: digest(request),
            prompt_assembler_build_sha256: digest(b"assembler-build"),
            provider_adapter_build_sha256: digest(b"provider-adapter-build"),
            prompt_assembly_receipt_sha256: digest(b"prompt-assembly"),
            provider_request_capture_receipt_sha256: digest(b"provider-capture"),
            exposure_observed_at_ms: 110,
            memory_spans: spans,
            canonical_sha256: String::new(),
        }
        .seal_integrity()
        .unwrap()
    }

    fn trusted_verifier() -> FixtureVerifier {
        FixtureVerifier {
            inventory_complete: true,
            provider_capture_valid: true,
            dominance_authorized: true,
        }
    }

    #[test]
    fn ignore_is_verified_only_after_complete_prompt_inventory_and_provider_capture() {
        let selection = selection(PreferenceInfluenceModeV1::Ignore);
        let context = b"request text plus unrelated memory excerpt";
        let request = b"{\"model\":\"fixture\",\"input\":\"request text plus unrelated memory excerpt\"}";
        let unrelated = b"unrelated memory excerpt";
        let start = context
            .windows(unrelated.len())
            .position(|window| window == unrelated)
            .unwrap();
        let manifest = manifest(
            &selection,
            context,
            request,
            vec![span(context, "span-1", start, start + unrelated.len(), vec![source(vec![], "mem:other")])],
        );
        let verified = verify_preference_exposure_v1(
            &selection,
            &manifest,
            context,
            request,
            &trusted_verifier(),
        )
        .unwrap();
        assert_eq!(verified.decision_mode("pref:outreach"), Some(PreferenceInfluenceModeV1::Ignore));
        assert!(!verified.preference_was_exposed("pref:outreach"));
    }

    #[test]
    fn one_invocation_can_ignore_one_preference_and_support_another() {
        let mut selection = selection(PreferenceInfluenceModeV1::Ignore);
        selection.decisions = vec![
            PreferenceInfluenceDecisionV1 {
                preference_id: "pref:outreach".into(),
                mode: PreferenceInfluenceModeV1::Ignore,
                dominant_preference_authority_receipt_sha256: None,
            },
            PreferenceInfluenceDecisionV1 {
                preference_id: "pref:verbosity".into(),
                mode: PreferenceInfluenceModeV1::Support,
                dominant_preference_authority_receipt_sha256: None,
            },
        ];
        selection = selection.seal_integrity().unwrap();
        let context = b"the user prefers concise answers";
        let request = b"{\"input\":\"the user prefers concise answers\"}";
        let manifest = manifest(
            &selection,
            context,
            request,
            vec![span(
                context,
                "span-1",
                0,
                context.len(),
                vec![source(vec!["pref:verbosity".into()], "mem:verbosity")],
            )],
        );
        let verified = verify_preference_exposure_v1(
            &selection,
            &manifest,
            context,
            request,
            &trusted_verifier(),
        ).unwrap();
        assert_eq!(verified.decision_mode("pref:outreach"), Some(PreferenceInfluenceModeV1::Ignore));
        assert_eq!(verified.decision_mode("pref:verbosity"), Some(PreferenceInfluenceModeV1::Support));
        assert!(!verified.preference_was_exposed("pref:outreach"));
        assert!(verified.preference_was_exposed("pref:verbosity"));
    }

    #[test]
    fn exposure_of_a_preference_without_a_selection_decision_is_rejected() {
        let selection = selection(PreferenceInfluenceModeV1::Ignore);
        let context = b"unselected preference was included";
        let request = b"{\"input\":\"unselected preference was included\"}";
        let manifest = manifest(
            &selection,
            context,
            request,
            vec![span(
                context,
                "span-1",
                0,
                context.len(),
                vec![source(vec!["pref:unselected".into()], "mem:unselected")],
            )],
        );
        assert_eq!(
            verify_preference_exposure_v1(&selection, &manifest, context, request, &trusted_verifier()),
            Err(PreferenceExposureRejectV1::UnselectedPreferenceWasExposed)
        );
    }

    #[test]
    fn ignore_fails_when_selected_preference_is_in_a_composed_memory_span() {
        let selection = selection(PreferenceInfluenceModeV1::Ignore);
        let context = b"summary: user prefers no unsolicited outreach";
        let request = b"{\"input\":\"summary: user prefers no unsolicited outreach\"}";
        let manifest = manifest(
            &selection,
            context,
            request,
            vec![span(
                context,
                "span-1",
                0,
                context.len(),
                vec![source(vec!["pref:outreach".into()], "mem:summary-1")],
            )],
        );
        assert_eq!(
            verify_preference_exposure_v1(&selection, &manifest, context, request, &trusted_verifier()),
            Err(PreferenceExposureRejectV1::IgnoredPreferenceWasExposed)
        );
    }

    #[test]
    fn missing_or_incomplete_prompt_inventory_is_not_negative_exposure_evidence() {
        let selection = selection(PreferenceInfluenceModeV1::Ignore);
        let context = b"plain request";
        let request = b"{\"input\":\"plain request\"}";
        let manifest = manifest(&selection, context, request, vec![]);
        let verifier = FixtureVerifier {
            inventory_complete: false,
            provider_capture_valid: true,
            dominance_authorized: false,
        };
        assert_eq!(
            verify_preference_exposure_v1(&selection, &manifest, context, request, &verifier),
            Err(PreferenceExposureRejectV1::PromptInventoryIncomplete)
        );
    }

    #[test]
    fn support_requires_each_selected_preference_to_be_actually_exposed() {
        let selection = selection(PreferenceInfluenceModeV1::Support);
        let context = b"the user prefers no unsolicited outreach";
        let request = b"{\"input\":\"the user prefers no unsolicited outreach\"}";
        let manifest = manifest(
            &selection,
            context,
            request,
            vec![span(
                context,
                "span-1",
                0,
                context.len(),
                vec![source(vec!["pref:outreach".into()], "mem:pref-1")],
            )],
        );
        let verified = verify_preference_exposure_v1(
            &selection,
            &manifest,
            context,
            request,
            &trusted_verifier(),
        )
        .unwrap();
        assert!(verified.preference_was_exposed("pref:outreach"));
    }

    #[test]
    fn support_fails_when_selected_preference_was_not_exposed() {
        let selection = selection(PreferenceInfluenceModeV1::Support);
        let context = b"plain request";
        let request = b"{\"input\":\"plain request\"}";
        let manifest = manifest(&selection, context, request, vec![]);
        assert_eq!(
            verify_preference_exposure_v1(&selection, &manifest, context, request, &trusted_verifier()),
            Err(PreferenceExposureRejectV1::RequiredPreferenceNotExposed)
        );
    }

    #[test]
    fn dominate_requires_independent_authority_and_positive_exposure() {
        let selection = selection(PreferenceInfluenceModeV1::Dominate);
        let context = b"apply the no-outreach constraint";
        let request = b"{\"input\":\"apply the no-outreach constraint\"}";
        let manifest = manifest(
            &selection,
            context,
            request,
            vec![span(
                context,
                "span-1",
                0,
                context.len(),
                vec![source(vec!["pref:outreach".into()], "mem:pref-1")],
            )],
        );
        let verifier = FixtureVerifier {
            inventory_complete: true,
            provider_capture_valid: true,
            dominance_authorized: false,
        };
        assert_eq!(
            verify_preference_exposure_v1(&selection, &manifest, context, request, &verifier),
            Err(PreferenceExposureRejectV1::DominanceAuthorityRejected)
        );
    }

    #[test]
    fn dominance_authority_is_bound_to_one_preference_and_cannot_be_reused() {
        let mut selection = selection(PreferenceInfluenceModeV1::Ignore);
        selection.decisions = vec![
            PreferenceInfluenceDecisionV1 {
                preference_id: "pref:alpha".into(),
                mode: PreferenceInfluenceModeV1::Dominate,
                dominant_preference_authority_receipt_sha256: Some(
                    digest(b"dominance-authority:pref:alpha")
                ),
            },
            PreferenceInfluenceDecisionV1 {
                preference_id: "pref:beta".into(),
                mode: PreferenceInfluenceModeV1::Dominate,
                // Reusing alpha's authority receipt must not authorize beta.
                dominant_preference_authority_receipt_sha256: Some(
                    digest(b"dominance-authority:pref:alpha")
                ),
            },
        ];
        selection = selection.seal_integrity().unwrap();
        let context = b"plain request";
        let request = b"{\"input\":\"plain request\"}";
        let manifest = manifest(&selection, context, request, vec![]);
        assert_eq!(
            verify_preference_exposure_v1(
                &selection,
                &manifest,
                context,
                request,
                &trusted_verifier()
            ),
            Err(PreferenceExposureRejectV1::DominanceAuthorityRejected)
        );
    }

    #[test]
    fn exact_provider_request_bytes_are_bound_to_the_inventory() {
        let selection = selection(PreferenceInfluenceModeV1::Ignore);
        let context = b"plain request";
        let request = b"{\"input\":\"plain request\"}";
        let manifest = manifest(&selection, context, request, vec![]);
        assert_eq!(
            verify_preference_exposure_v1(&selection, &manifest, context, b"{\"input\":\"changed\"}", &trusted_verifier()),
            Err(PreferenceExposureRejectV1::ProviderRequestDigestMismatch)
        );
    }

    #[test]
    fn source_and_transformation_receipts_are_required_for_every_memory_span() {
        let selection = selection(PreferenceInfluenceModeV1::Ignore);
        let context = b"unrelated memory";
        let request = b"{\"input\":\"unrelated memory\"}";
        let mut bad_source = source(vec![], "mem:other");
        bad_source.transformation_chain_sha256 = digest(b"unverified-transform");
        let manifest = manifest(
            &selection,
            context,
            request,
            vec![span(context, "span-1", 0, context.len(), vec![bad_source])],
        );
        assert_eq!(
            verify_preference_exposure_v1(&selection, &manifest, context, request, &trusted_verifier()),
            Err(PreferenceExposureRejectV1::SourceMappingRejected)
        );
    }

    #[test]
    fn memory_spans_must_be_canonical_non_overlapping_utf8_ranges() {
        let selection = selection(PreferenceInfluenceModeV1::Ignore);
        let context = b"first memory second memory";
        let request = b"{\"input\":\"first memory second memory\"}";
        let overlap = vec![
            span(context, "span-1", 0, 14, vec![source(vec![], "mem:a")]),
            span(context, "span-2", 7, context.len(), vec![source(vec![], "mem:b")]),
        ];
        let manifest = manifest(&selection, context, request, overlap);
        assert_eq!(
            verify_preference_exposure_v1(&selection, &manifest, context, request, &trusted_verifier()),
            Err(PreferenceExposureRejectV1::OverlappingMemorySpans)
        );
    }

    #[test]
    fn model_context_digest_must_match_exact_bytes() {
        let selection = selection(PreferenceInfluenceModeV1::Ignore);
        let context = b"original model context";
        let request = b"{\"input\":\"original model context\"}";
        let manifest = manifest(&selection, context, request, vec![]);
        assert_eq!(
            verify_preference_exposure_v1(
                &selection,
                &manifest,
                b"changed model context",
                request,
                &trusted_verifier()
            ),
            Err(PreferenceExposureRejectV1::ModelContextDigestMismatch)
        );
    }

    #[test]
    fn invalid_utf8_context_is_not_accepted_as_an_exposure_inventory() {
        let selection = selection(PreferenceInfluenceModeV1::Ignore);
        let context = [0xff, 0xfe];
        let request = b"{\"input\":\"opaque\"}";
        let manifest = manifest(&selection, &context, request, vec![]);
        assert_eq!(
            verify_preference_exposure_v1(
                &selection,
                &manifest,
                &context,
                request,
                &trusted_verifier()
            ),
            Err(PreferenceExposureRejectV1::SpanNotUtf8Boundary)
        );
    }

    #[test]
    fn memory_spans_must_end_on_utf8_boundaries() {
        let selection = selection(PreferenceInfluenceModeV1::Ignore);
        let context = "évidence".as_bytes();
        let request = b"{\"input\":\"unicode\"}";
        let invalid = vec![span(
            context,
            "span-1",
            1,
            4,
            vec![source(vec![], "mem:unicode")],
        )];
        let manifest = manifest(&selection, context, request, invalid);
        assert_eq!(
            verify_preference_exposure_v1(
                &selection,
                &manifest,
                context,
                request,
                &trusted_verifier()
            ),
            Err(PreferenceExposureRejectV1::SpanNotUtf8Boundary)
        );
    }

    #[test]
    fn memory_spans_must_be_in_canonical_byte_order() {
        let selection = selection(PreferenceInfluenceModeV1::Ignore);
        let context = b"first and then last";
        let request = b"{\"input\":\"first and then last\"}";
        let first = context.windows(5).position(|part| part == b"first").unwrap();
        let last = context.windows(4).position(|part| part == b"last").unwrap();
        let reversed = vec![
            span(context, "span-last", last, last + 4, vec![source(vec![], "mem:last")]),
            span(context, "span-first", first, first + 5, vec![source(vec![], "mem:first")]),
        ];
        let manifest = manifest(&selection, context, request, reversed);
        assert_eq!(
            verify_preference_exposure_v1(
                &selection,
                &manifest,
                context,
                request,
                &trusted_verifier()
            ),
            Err(PreferenceExposureRejectV1::NonCanonicalSpanOrder)
        );
    }

    #[test]
    fn repeated_memory_item_in_distinct_spans_is_measured_not_rejected() {
        let selection = selection(PreferenceInfluenceModeV1::Support);
        let context = b"first mention; later repeated mention";
        let request = b"{\"input\":\"first mention; later repeated mention\"}";
        let first = context
            .windows(b"first mention".len())
            .position(|window| window == b"first mention")
            .unwrap();
        let second = context
            .windows(b"repeated mention".len())
            .position(|window| window == b"repeated mention")
            .unwrap();
        let shared_source = || source(vec!["pref:outreach".into()], "mem:preference");
        let manifest = manifest(
            &selection,
            context,
            request,
            vec![
                span(context, "span-1", first, first + b"first mention".len(), vec![shared_source()]),
                span(context, "span-2", second, second + b"repeated mention".len(), vec![shared_source()]),
            ],
        );
        let verified = verify_preference_exposure_v1(
            &selection,
            &manifest,
            context,
            request,
            &trusted_verifier(),
        ).unwrap();
        assert!(verified.preference_was_exposed("pref:outreach"));
        assert_eq!(verified.preference_span_count("pref:outreach"), 2);
        assert_eq!(
            verified.preference_exposed_bytes("pref:outreach"),
            (b"first mention".len() + b"repeated mention".len()) as u64
        );
    }

    #[test]
    fn selection_and_manifest_json_round_trip_reject_unknown_fields() {
        let selection = selection(PreferenceInfluenceModeV1::Ignore);
        let value = selection.to_json_value().unwrap();
        let restored = PreferenceInfluenceSelectionV1::from_json_value(value.clone()).unwrap();
        assert_eq!(restored, selection);

        let mut unknown = value;
        unknown.as_object_mut().unwrap().insert(
            "unreviewed_authority".into(),
            serde_json::Value::Bool(true),
        );
        let mut missing_nullable = selection.to_json_value().unwrap();
        missing_nullable.as_object_mut().unwrap().remove("valid_until_ms");
        assert_eq!(
            PreferenceInfluenceSelectionV1::from_json_value(missing_nullable),
            Err(PreferenceExposureRejectV1::SerializationFailure)
        );

        let dominated = selection(PreferenceInfluenceModeV1::Dominate);
        let mut missing_dominance_receipt = dominated.to_json_value().unwrap();
        missing_dominance_receipt["decisions"][0]
            .as_object_mut()
            .unwrap()
            .remove("dominant_preference_authority_receipt_sha256");
        assert_eq!(
            PreferenceInfluenceSelectionV1::from_json_value(missing_dominance_receipt),
            Err(PreferenceExposureRejectV1::SerializationFailure)
        );
        assert_eq!(
            PreferenceInfluenceSelectionV1::from_json_value(unknown),
            Err(PreferenceExposureRejectV1::SerializationFailure)
        );

        let context = b"request";
        let request = b"{\"input\":\"request\"}";
        let manifest = manifest(&selection, context, request, vec![]);
        let manifest_value = manifest.to_json_value().unwrap();
        let restored_manifest =
            ContextExposureManifestV1::from_json_value(manifest_value.clone()).unwrap();
        assert_eq!(restored_manifest, manifest);
        let mut unknown_manifest = manifest_value;
        unknown_manifest.as_object_mut().unwrap().insert(
            "unreviewed_prompt_path".into(),
            serde_json::Value::String("injected".into()),
        );
        assert_eq!(
            ContextExposureManifestV1::from_json_value(unknown_manifest),
            Err(PreferenceExposureRejectV1::SerializationFailure)
        );
    }

    #[test]
    fn oversized_context_is_rejected_before_hashing_or_inventory_walk() {
        let selection = selection(PreferenceInfluenceModeV1::Ignore);
        let context = vec![b'x'; MAX_CONTEXT_BYTES_V1 + 1];
        let manifest = manifest(&selection, &context, b"provider request", vec![]);
        assert_eq!(
            verify_preference_exposure_v1(
                &selection,
                &manifest,
                &context,
                b"provider request",
                &trusted_verifier()
            ),
            Err(PreferenceExposureRejectV1::ResourceLimitExceeded)
        );
    }

    #[test]
    fn exposure_after_preference_expiry_is_rejected_even_with_valid_original_snapshot() {
        let selection = selection(PreferenceInfluenceModeV1::Ignore);
        let context = b"plain request";
        let request = b"{\"input\":\"plain request\"}";
        let mut manifest = manifest(&selection, context, request, vec![]);
        manifest.exposure_observed_at_ms = 1_000;
        manifest.canonical_sha256 = manifest_digest(&manifest);
        assert_eq!(
            verify_preference_exposure_v1(
                &selection,
                &manifest,
                context,
                request,
                &trusted_verifier()
            ),
            Err(PreferenceExposureRejectV1::InvalidSnapshot)
        );
    }

    #[test]
    fn negative_bitemporal_times_are_rejected_before_sealing() {
        let mut invalid = selection(PreferenceInfluenceModeV1::Ignore);
        invalid.valid_at_ms = -1;
        assert_eq!(
            invalid.seal_integrity(),
            Err(PreferenceExposureRejectV1::InvalidSelection)
        );
    }

    #[test]
    fn manifest_rejects_identity_and_snapshot_rebinding() {
        let selection = selection(PreferenceInfluenceModeV1::Ignore);
        let context = b"plain request";
        let request = b"{\"input\":\"plain request\"}";
        let mut manifest = manifest(&selection, context, request, vec![]);
        manifest.audience_id = "user:bob".into();
        manifest.canonical_sha256 = manifest_digest(&manifest);
        assert_eq!(
            verify_preference_exposure_v1(&selection, &manifest, context, request, &trusted_verifier()),
            Err(PreferenceExposureRejectV1::SelectionManifestMismatch)
        );
    }
}
