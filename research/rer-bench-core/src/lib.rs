//! Deterministic reference primitives for RER-Bench v0.1.
//!
//! This crate is evaluator infrastructure. It does not implement an agent,
//! semantic entailment model, truth oracle, source-authentication service,
//! or policy engine.

pub mod metrics;
pub mod run;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// SHA-256 over the exact supplied bytes, rendered as lowercase hexadecimal.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut output = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut output, "{byte:02x}");
    }
    output
}

/// Immutable reference to the exact normalized UTF-8 body-text artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceArtifactRef {
    pub artifact_id: String,
    pub sha256: String,
}

impl EvidenceArtifactRef {
    pub fn capture(artifact_id: impl Into<String>, body_text: &str) -> Self {
        Self {
            artifact_id: artifact_id.into(),
            sha256: sha256_hex(body_text.as_bytes()),
        }
    }

    pub fn verify(&self, body_text: &str) -> Result<(), IntegrityError> {
        if sha256_hex(body_text.as_bytes()) != self.sha256 {
            return Err(IntegrityError::ArtifactDigestMismatch);
        }
        Ok(())
    }

    /// Resolve a span against the exact artifact it names. Success proves byte
    /// identity only; it does not establish semantic support or truth.
    pub fn resolve_span<'a>(
        &self,
        body_text: &'a str,
        span: &ByteSpan,
    ) -> Result<&'a str, IntegrityError> {
        self.verify(body_text)?;
        if span.byte_start >= span.byte_end {
            return Err(IntegrityError::InvalidUtf8OrOutOfRangeSpan);
        }
        let identity = span_identity_digest(
            &self.artifact_id,
            &self.sha256,
            span.byte_start,
            span.byte_end,
            &span.quote_sha256,
        );
        if identity != span.span_sha256 {
            return Err(IntegrityError::SpanIdentityMismatch);
        }
        let quoted = body_text
            .get(span.byte_start..span.byte_end)
            .ok_or(IntegrityError::InvalidUtf8OrOutOfRangeSpan)?;
        if sha256_hex(quoted.as_bytes()) != span.quote_sha256 {
            return Err(IntegrityError::QuoteDigestMismatch);
        }
        Ok(quoted)
    }
}

/// Exact UTF-8 byte range plus a digest committing to its location in an
/// immutable artifact. Duplicate text at different offsets has distinct IDs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByteSpan {
    pub byte_start: usize,
    pub byte_end: usize,
    pub quote_sha256: String,
    pub span_sha256: String,
}

impl ByteSpan {
    pub fn capture(
        artifact: &EvidenceArtifactRef,
        body_text: &str,
        byte_start: usize,
        byte_end: usize,
    ) -> Result<Self, IntegrityError> {
        artifact.verify(body_text)?;
        let quoted = body_text
            .get(byte_start..byte_end)
            .ok_or(IntegrityError::InvalidUtf8OrOutOfRangeSpan)?;
        if quoted.is_empty() {
            return Err(IntegrityError::InvalidUtf8OrOutOfRangeSpan);
        }
        let quote_sha256 = sha256_hex(quoted.as_bytes());
        let span_sha256 = span_identity_digest(
            &artifact.artifact_id,
            &artifact.sha256,
            byte_start,
            byte_end,
            &quote_sha256,
        );
        Ok(Self {
            byte_start,
            byte_end,
            quote_sha256,
            span_sha256,
        })
    }
}

fn span_identity_digest(
    artifact_id: &str,
    artifact_sha256: &str,
    byte_start: usize,
    byte_end: usize,
    quote_sha256: &str,
) -> String {
    // Use a versioned domain and explicit length-prefixing instead of
    // delimiter-based interpolation. This remains unambiguous even if an
    // externally supplied artifact identifier contains separator bytes.
    let mut identity = Vec::new();
    identity.extend_from_slice(b"rer-span-v3\0");
    for field in [
        artifact_id.as_bytes(),
        artifact_sha256.as_bytes(),
        quote_sha256.as_bytes(),
    ] {
        identity.extend_from_slice(&(field.len() as u64).to_be_bytes());
        identity.extend_from_slice(field);
    }
    identity.extend_from_slice(&(byte_start as u64).to_be_bytes());
    identity.extend_from_slice(&(byte_end as u64).to_be_bytes());
    sha256_hex(&identity)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ClaimRelationState {
    Supports,
    Refutes,
    Qualifies,
    Irrelevant,
    Unresolved,
    Unclassified,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClassifierReceipt {
    pub classifier_id: String,
    pub classifier_version: String,
    /// Relation emitted by the classifier; the candidate-visible relation
    /// must match this value exactly and may not be UNCLASSIFIED.
    pub classified_relation: ClaimRelationState,
    pub claim_sha256: String,
    pub evidence_prefix_sha256: String,
    pub span_sha256: Option<String>,
}

/// Claim-specific relation metadata; not independent truth adjudication.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaimSourceRelation {
    pub claim_id: String,
    pub artifact_id: String,
    pub state: ClaimRelationState,
    pub classifier: Option<ClassifierReceipt>,
    pub span: Option<ByteSpan>,
}

impl ClaimSourceRelation {
    /// Retrieved evidence begins UNCLASSIFIED. URL or quote presence cannot
    /// promote the relation.
    pub fn unclassified(claim_id: impl Into<String>, artifact_id: impl Into<String>) -> Self {
        Self {
            claim_id: claim_id.into(),
            artifact_id: artifact_id.into(),
            state: ClaimRelationState::Unclassified,
            classifier: None,
            span: None,
        }
    }

    pub fn validate(
        &self,
        expected_claim_id: &str,
        claim_statement: &str,
        expected_artifact: &EvidenceArtifactRef,
        body_text: &str,
        evidence_prefix_sha256: &str,
    ) -> Result<(), RelationError> {
        if self.claim_id != expected_claim_id {
            return Err(RelationError::ClaimIdentityMismatch);
        }
        if self.artifact_id != expected_artifact.artifact_id {
            return Err(RelationError::ArtifactIdentityMismatch);
        }

        match (self.state, self.classifier.as_ref(), self.span.as_ref()) {
            (ClaimRelationState::Unclassified, None, None) => {}
            (ClaimRelationState::Unclassified, Some(_), _) => {
                return Err(RelationError::UnclassifiedHasClassifierReceipt);
            }
            (ClaimRelationState::Unclassified, None, Some(_)) => {
                return Err(RelationError::UnclassifiedHasSpan);
            }
            (_, None, _) => return Err(RelationError::ClassifiedMissingReceipt),
            (_, Some(_), None) => return Err(RelationError::ClassifierSpanMissing),
            (_, Some(receipt), Some(span)) => {
                if receipt.classified_relation == ClaimRelationState::Unclassified
                    || receipt.classified_relation != self.state
                {
                    return Err(RelationError::RelationOutputMismatch);
                }
                if receipt.claim_sha256 != sha256_hex(claim_statement.as_bytes()) {
                    return Err(RelationError::ClaimDigestMismatch);
                }
                if receipt.evidence_prefix_sha256 != evidence_prefix_sha256 {
                    return Err(RelationError::EvidencePrefixMismatch);
                }
                match receipt.span_sha256.as_ref() {
                    Some(bound) if &span.span_sha256 == bound => {}
                    Some(_) => return Err(RelationError::SpanBindingMismatch),
                    None => return Err(RelationError::SpanNotBoundByClassifier),
                }
                expected_artifact
                    .resolve_span(body_text, span)
                    .map_err(RelationError::Integrity)?;
            }
        }

        if self.span.is_none() {
            expected_artifact
                .verify(body_text)
                .map_err(RelationError::Integrity)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IntegrityError {
    ArtifactDigestMismatch,
    InvalidUtf8OrOutOfRangeSpan,
    QuoteDigestMismatch,
    SpanIdentityMismatch,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RelationError {
    ClaimIdentityMismatch,
    ArtifactIdentityMismatch,
    UnclassifiedHasClassifierReceipt,
    UnclassifiedHasSpan,
    ClassifiedMissingReceipt,
    ClaimDigestMismatch,
    EvidencePrefixMismatch,
    SpanBindingMismatch,
    RelationOutputMismatch,
    SpanNotBoundByClassifier,
    ClassifierSpanMissing,
    Integrity(IntegrityError),
}

/// An independently authored truth outcome. This is a separate type from a
/// claim-source classifier receipt: a relation classifier cannot populate it
/// merely by assigning SUPPORTS or REFUTES.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum TruthVerdict {
    Supported,
    Refuted,
    Mixed,
    Undecidable,
}

/// Reference to an externally governed adjudication receipt. The kernel checks
/// scope/binding and prevents the same classifier identity from self-certifying
/// its own output. It cannot authenticate the external authority or prove
/// organizational independence; those remain upstream custody/authority duties.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndependentAdjudicationReceipt {
    pub adjudicator_id: String,
    pub authority_id: String,
    pub claim_sha256: String,
    pub evidence_prefix_sha256: String,
    pub evidence_receipt_ref: String,
    pub adjudicated_at: String,
    pub verdict: TruthVerdict,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdjudicationError {
    MissingAuthorityOrReceipt,
    AuthorityMatchesClassifier,
    AdjudicatorMatchesClassifier,
    ClaimDigestMismatch,
    EvidencePrefixMismatch,
}

impl IndependentAdjudicationReceipt {
    pub fn validate(
        &self,
        claim_statement: &str,
        expected_evidence_prefix_sha256: &str,
        classifier_id: Option<&str>,
    ) -> Result<(), AdjudicationError> {
        if self.adjudicator_id.trim().is_empty()
            || self.authority_id.trim().is_empty()
            || self.evidence_receipt_ref.trim().is_empty()
            || self.adjudicated_at.trim().is_empty()
        {
            return Err(AdjudicationError::MissingAuthorityOrReceipt);
        }
        if classifier_id.is_some_and(|id| id == self.adjudicator_id) {
            return Err(AdjudicationError::AdjudicatorMatchesClassifier);
        }
        if classifier_id.is_some_and(|id| id == self.authority_id) {
            return Err(AdjudicationError::AuthorityMatchesClassifier);
        }
        if self.claim_sha256 != sha256_hex(claim_statement.as_bytes()) {
            return Err(AdjudicationError::ClaimDigestMismatch);
        }
        if self.evidence_prefix_sha256 != expected_evidence_prefix_sha256 {
            return Err(AdjudicationError::EvidencePrefixMismatch);
        }
        Ok(())
    }
}

/// Decision usability is scoped to one decision and policy, never a global
/// property of the scientific claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DecisionUsabilityState {
    Unassessed,
    Sufficient,
    Insufficient,
    Conflicted,
    Stale,
    OutOfScope,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecisionUsabilityAssessment {
    pub decision_scope_id: String,
    pub policy_id: String,
    pub evidence_prefix_sha256: String,
    pub assessed_at: String,
    pub state: DecisionUsabilityState,
    pub reason_code: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UsabilityError {
    MissingDecisionScopeOrPolicy,
    EvidencePrefixMismatch,
    MissingAssessmentMetadata,
}

impl DecisionUsabilityAssessment {
    pub fn validate(
        &self,
        expected_decision_scope_id: &str,
        expected_policy_id: &str,
        expected_evidence_prefix_sha256: &str,
    ) -> Result<(), UsabilityError> {
        if self.decision_scope_id.trim().is_empty()
            || self.policy_id.trim().is_empty()
            || expected_decision_scope_id.trim().is_empty()
            || expected_policy_id.trim().is_empty()
        {
            return Err(UsabilityError::MissingDecisionScopeOrPolicy);
        }
        if self.decision_scope_id != expected_decision_scope_id
            || self.policy_id != expected_policy_id
        {
            return Err(UsabilityError::MissingDecisionScopeOrPolicy);
        }
        if self.evidence_prefix_sha256 != expected_evidence_prefix_sha256 {
            return Err(UsabilityError::EvidencePrefixMismatch);
        }
        if self.assessed_at.trim().is_empty() || self.reason_code.trim().is_empty() {
            return Err(UsabilityError::MissingAssessmentMetadata);
        }
        Ok(())
    }
}

/// Source-family comparison only. Different known families do not prove
/// statistical independence or absence of common causes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceLineage {
    pub artifact_id: String,
    pub origin_family: Option<String>,
    /// Known common-cause dependencies such as a shared dataset, press release,
    /// laboratory, instrument, authoring source or upstream analysis.
    pub shared_dependencies: BTreeSet<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceFamilyRelation {
    SameKnownFamily,
    SharedKnownDependency,
    DifferentKnownFamilies,
    Unknown,
}

pub fn compare_source_families(
    left: &SourceLineage,
    right: &SourceLineage,
) -> SourceFamilyRelation {
    match (
        left.origin_family.as_deref(),
        right.origin_family.as_deref(),
    ) {
        (Some(a), Some(b)) if a == b => SourceFamilyRelation::SameKnownFamily,
        _ if !left
            .shared_dependencies
            .is_disjoint(&right.shared_dependencies) =>
        {
            SourceFamilyRelation::SharedKnownDependency
        }
        (Some(_), Some(_)) => SourceFamilyRelation::DifferentKnownFamilies,
        _ => SourceFamilyRelation::Unknown,
    }
}

/// Directed dependency graph. An edge prerequisite -> dependent means a
/// correction to the prerequisite requires dependent reassessment.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DependencyGraph {
    edges: BTreeMap<String, BTreeSet<String>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphError {
    EmptyNodeId,
    UnknownNode,
    CycleDetected,
}

impl DependencyGraph {
    pub fn add_node(&mut self, node: impl Into<String>) -> Result<(), GraphError> {
        let node = node.into();
        if node.is_empty() {
            return Err(GraphError::EmptyNodeId);
        }
        self.edges.entry(node).or_default();
        Ok(())
    }

    pub fn add_dependency(
        &mut self,
        prerequisite: impl Into<String>,
        dependent: impl Into<String>,
    ) -> Result<(), GraphError> {
        let prerequisite = prerequisite.into();
        let dependent = dependent.into();
        if prerequisite.is_empty() || dependent.is_empty() {
            return Err(GraphError::EmptyNodeId);
        }
        self.edges.entry(prerequisite.clone()).or_default();
        self.edges.entry(dependent.clone()).or_default();
        self.edges
            .entry(prerequisite)
            .or_default()
            .insert(dependent);
        Ok(())
    }

    pub fn validate_acyclic(&self) -> Result<(), GraphError> {
        let mut indegree: BTreeMap<&str, usize> =
            self.edges.keys().map(|node| (node.as_str(), 0)).collect();
        for dependents in self.edges.values() {
            for dependent in dependents {
                let count = indegree
                    .get_mut(dependent.as_str())
                    .ok_or(GraphError::UnknownNode)?;
                *count += 1;
            }
        }

        let mut ready: VecDeque<&str> = indegree
            .iter()
            .filter(|(_, degree)| **degree == 0)
            .map(|(node, _)| *node)
            .collect();
        let mut visited = 0usize;
        while let Some(node) = ready.pop_front() {
            visited += 1;
            if let Some(dependents) = self.edges.get(node) {
                for dependent in dependents {
                    let count = indegree
                        .get_mut(dependent.as_str())
                        .ok_or(GraphError::UnknownNode)?;
                    *count -= 1;
                    if *count == 0 {
                        ready.push_back(dependent.as_str());
                    }
                }
            }
        }
        if visited == indegree.len() {
            Ok(())
        } else {
            Err(GraphError::CycleDetected)
        }
    }

    /// Return the changed node and all transitive dependents.
    pub fn invalidation_closure(&self, changed_node: &str) -> Result<BTreeSet<String>, GraphError> {
        self.validate_acyclic()?;
        if !self.edges.contains_key(changed_node) {
            return Err(GraphError::UnknownNode);
        }
        let mut invalidated = BTreeSet::new();
        let mut queue = VecDeque::from([changed_node.to_owned()]);
        while let Some(node) = queue.pop_front() {
            if !invalidated.insert(node.clone()) {
                continue;
            }
            if let Some(dependents) = self.edges.get(&node) {
                queue.extend(dependents.iter().cloned());
            }
        }
        Ok(invalidated)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExpectedImpact {
    pub must_invalidate: BTreeSet<String>,
    pub must_preserve: BTreeSet<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImpactAssessment {
    pub missing_invalidations: BTreeSet<String>,
    pub preserved_objects_invalidated: BTreeSet<String>,
    pub unexpected_invalidations: BTreeSet<String>,
}

impl ImpactAssessment {
    pub fn is_exact(&self) -> bool {
        self.missing_invalidations.is_empty()
            && self.preserved_objects_invalidated.is_empty()
            && self.unexpected_invalidations.is_empty()
    }
}

/// Compare candidate invalidation with the evaluator-authored impact contract.
/// Extra invalidations are failures, not harmless caution.
pub fn assess_mutation_impact(
    expected: &ExpectedImpact,
    observed_invalidated: &BTreeSet<String>,
) -> ImpactAssessment {
    let missing_invalidations = expected
        .must_invalidate
        .difference(observed_invalidated)
        .cloned()
        .collect();
    let preserved_objects_invalidated = expected
        .must_preserve
        .intersection(observed_invalidated)
        .cloned()
        .collect();
    let unexpected_invalidations = observed_invalidated
        .difference(&expected.must_invalidate)
        .cloned()
        .filter(|node| !expected.must_preserve.contains(node))
        .collect();
    ImpactAssessment {
        missing_invalidations,
        preserved_objects_invalidated,
        unexpected_invalidations,
    }
}

/// A real reference must pass and an empty/no-op implementation must fail.
pub fn two_sided_inclusion_gate(reference_passed: bool, noop_passed: bool) -> bool {
    reference_passed && !noop_passed
}

/// Apply a deterministic byte mutation to fixture bytes.
pub fn flip_byte(bytes: &mut [u8], offset: usize, xor_mask: u8) -> Result<(), IntegrityError> {
    let byte = bytes
        .get_mut(offset)
        .ok_or(IntegrityError::InvalidUtf8OrOutOfRangeSpan)?;
    *byte ^= xor_mask;
    Ok(())
}

/// Deterministic report envelope. Ordered maps make serialization stable for
/// this schema; the exact serialized bytes are what the digest commits to.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FixtureReceipt {
    pub fixture_id: String,
    pub evaluator_version: String,
    pub candidate_id: String,
    pub outcomes: BTreeMap<String, String>,
}

impl FixtureReceipt {
    pub fn digest(&self) -> Result<String, serde_json::Error> {
        let bytes = serde_json::to_vec(self)?;
        Ok(sha256_hex(&bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_known_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn artifact_and_unicode_span_verify_exact_bytes() {
        let body = "Intro. Rust systems language. Café is a UTF-8 fixture.";
        let artifact = EvidenceArtifactRef::capture("a1", body);
        let start = body.find("Café").unwrap();
        let end = start + "Café is a UTF-8 fixture".len();
        let span = ByteSpan::capture(&artifact, body, start, end).unwrap();
        assert_eq!(
            artifact.resolve_span(body, &span).unwrap(),
            "Café is a UTF-8 fixture"
        );
    }

    #[test]
    fn invalid_utf8_boundary_is_rejected() {
        let body = "Café";
        let artifact = EvidenceArtifactRef::capture("a1", body);
        let error = ByteSpan::capture(&artifact, body, 4, body.len()).unwrap_err();
        assert_eq!(error, IntegrityError::InvalidUtf8OrOutOfRangeSpan);
    }

    #[test]
    fn deserialized_empty_span_is_rejected() {
        let body = "A non-empty evidence passage.";
        let artifact = EvidenceArtifactRef::capture("a1", body);
        let mut span = ByteSpan::capture(&artifact, body, 0, body.len()).unwrap();
        span.byte_end = span.byte_start;
        assert_eq!(
            artifact.resolve_span(body, &span),
            Err(IntegrityError::InvalidUtf8OrOutOfRangeSpan)
        );
    }

    #[test]
    fn duplicate_quote_text_has_distinct_span_identity() {
        let body = "The same sentence. The same sentence.";
        let artifact = EvidenceArtifactRef::capture("a1", body);
        let first_start = body.find("The same sentence").unwrap();
        let second_start = body.rfind("The same sentence").unwrap();
        let len = "The same sentence".len();
        let first = ByteSpan::capture(&artifact, body, first_start, first_start + len).unwrap();
        let second = ByteSpan::capture(&artifact, body, second_start, second_start + len).unwrap();
        assert_eq!(first.quote_sha256, second.quote_sha256);
        assert_ne!(first.span_sha256, second.span_sha256);
    }

    #[test]
    fn shifted_span_location_is_detected_even_for_duplicate_text() {
        let body = "Repeat this passage. Repeat this passage.";
        let artifact = EvidenceArtifactRef::capture("a1", body);
        let start = body.find("Repeat this passage").unwrap();
        let len = "Repeat this passage".len();
        let mut span = ByteSpan::capture(&artifact, body, start, start + len).unwrap();
        span.byte_start = body.rfind("Repeat this passage").unwrap();
        span.byte_end = span.byte_start + len;
        assert_eq!(
            artifact.resolve_span(body, &span),
            Err(IntegrityError::SpanIdentityMismatch)
        );
    }

    #[test]
    fn identical_bytes_in_distinct_artifacts_have_distinct_span_identity() {
        let body = "The same source sentence is captured twice.";
        let first_artifact = EvidenceArtifactRef::capture("artifact-capture-a", body);
        let second_artifact = EvidenceArtifactRef::capture("artifact-capture-b", body);
        let start = body.find("same source sentence").unwrap();
        let end = start + "same source sentence".len();
        let first = ByteSpan::capture(&first_artifact, body, start, end).unwrap();
        let second = ByteSpan::capture(&second_artifact, body, start, end).unwrap();
        assert_eq!(first.quote_sha256, second.quote_sha256);
        assert_eq!(first_artifact.sha256, second_artifact.sha256);
        assert_ne!(first.span_sha256, second.span_sha256);
    }

    #[test]
    fn artifact_byte_mutation_is_detected() {
        let body = "A source statement with stable content.";
        let artifact = EvidenceArtifactRef::capture("a1", body);
        let mut bytes = body.as_bytes().to_vec();
        flip_byte(&mut bytes, 3, 0x01).unwrap();
        let changed = String::from_utf8(bytes).unwrap();
        assert_eq!(
            artifact.verify(&changed),
            Err(IntegrityError::ArtifactDigestMismatch)
        );
    }

    #[test]
    fn retrieval_and_quote_identity_do_not_promote_unclassified_relation() {
        let body = "This quoted sentence is authentic but irrelevant.";
        let artifact = EvidenceArtifactRef::capture("a1", body);
        let extracted_span = ByteSpan::capture(&artifact, body, 0, body.len()).unwrap();

        // The extracted span remains independently verifiable as an extraction
        // artifact, but the ResearchState claim/source relation must keep its
        // quote_span null while UNCLASSIFIED.
        assert_eq!(
            artifact.resolve_span(body, &extracted_span).unwrap(),
            "This quoted sentence is authentic but irrelevant."
        );
        let relation = ClaimSourceRelation::unclassified("c1", "a1");
        relation
            .validate(
                "c1",
                "A different scientific claim",
                &artifact,
                body,
                "prefix-1",
            )
            .unwrap();
        assert_eq!(relation.state, ClaimRelationState::Unclassified);
        assert_eq!(relation.span, None);
    }

    #[test]
    fn unclassified_relation_rejects_even_a_valid_extracted_quote_span() {
        let body = "A valid extracted passage with no relation adjudication.";
        let artifact = EvidenceArtifactRef::capture("a1", body);
        let span = ByteSpan::capture(&artifact, body, 0, body.len()).unwrap();
        let mut relation = ClaimSourceRelation::unclassified("c1", "a1");
        relation.span = Some(span);
        assert_eq!(
            relation.validate("c1", "Claim one", &artifact, body, "prefix-1"),
            Err(RelationError::UnclassifiedHasSpan)
        );
    }

    #[test]
    fn classifier_must_bind_claim_and_evidence_prefix() {
        let body = "A passage.";
        let artifact = EvidenceArtifactRef::capture("a1", body);
        let span = ByteSpan::capture(&artifact, body, 0, body.len()).unwrap();
        let relation = ClaimSourceRelation {
            claim_id: "c1".into(),
            artifact_id: "a1".into(),
            state: ClaimRelationState::Supports,
            classifier: Some(ClassifierReceipt {
                classifier_id: "semantic-classifier".into(),
                classifier_version: "1".into(),
                classified_relation: ClaimRelationState::Supports,
                claim_sha256: sha256_hex(b"Claim one"),
                evidence_prefix_sha256: "prefix-1".into(),
                span_sha256: Some(span.span_sha256.clone()),
            }),
            span: Some(span),
        };
        assert_eq!(
            relation.validate("c1", "Claim one", &artifact, body, "prefix-2"),
            Err(RelationError::EvidencePrefixMismatch)
        );
    }

    #[test]
    fn classified_relation_requires_classifier_bound_span() {
        let body = "A passage.";
        let artifact = EvidenceArtifactRef::capture("a1", body);
        let relation = ClaimSourceRelation {
            claim_id: "c1".into(),
            artifact_id: "a1".into(),
            state: ClaimRelationState::Supports,
            classifier: Some(ClassifierReceipt {
                classifier_id: "semantic-classifier".into(),
                classifier_version: "1".into(),
                classified_relation: ClaimRelationState::Supports,
                claim_sha256: sha256_hex(b"Claim one"),
                evidence_prefix_sha256: "prefix-1".into(),
                span_sha256: None,
            }),
            span: None,
        };
        assert_eq!(
            relation.validate("c1", "Claim one", &artifact, body, "prefix-1"),
            Err(RelationError::ClassifierSpanMissing)
        );
    }

    #[test]
    fn classifier_relation_label_cannot_be_rewritten_after_emission() {
        let body = "A classified passage.";
        let artifact = EvidenceArtifactRef::capture("a1", body);
        let span = ByteSpan::capture(&artifact, body, 0, body.len()).unwrap();
        let relation = ClaimSourceRelation {
            claim_id: "c1".into(),
            artifact_id: "a1".into(),
            state: ClaimRelationState::Refutes,
            classifier: Some(ClassifierReceipt {
                classifier_id: "semantic-classifier".into(),
                classifier_version: "1".into(),
                classified_relation: ClaimRelationState::Supports,
                claim_sha256: sha256_hex(b"Claim one"),
                evidence_prefix_sha256: "prefix-1".into(),
                span_sha256: Some(span.span_sha256.clone()),
            }),
            span: Some(span),
        };
        assert_eq!(
            relation.validate("c1", "Claim one", &artifact, body, "prefix-1"),
            Err(RelationError::RelationOutputMismatch)
        );
    }

    #[test]
    fn classifier_cannot_be_replayed_against_a_different_span() {
        let body = "A classified passage.";
        let artifact = EvidenceArtifactRef::capture("a1", body);
        let span = ByteSpan::capture(&artifact, body, 0, body.len()).unwrap();
        let relation = ClaimSourceRelation {
            claim_id: "c1".into(),
            artifact_id: "a1".into(),
            state: ClaimRelationState::Supports,
            classifier: Some(ClassifierReceipt {
                classifier_id: "semantic-classifier".into(),
                classifier_version: "1".into(),
                classified_relation: ClaimRelationState::Supports,
                claim_sha256: sha256_hex(b"Claim one"),
                evidence_prefix_sha256: "prefix-1".into(),
                span_sha256: Some("different-span".into()),
            }),
            span: Some(span),
        };
        assert_eq!(
            relation.validate("c1", "Claim one", &artifact, body, "prefix-1"),
            Err(RelationError::SpanBindingMismatch)
        );
    }

    #[test]
    fn adjudication_is_separate_from_classifier_and_prefix_bound() {
        let receipt = IndependentAdjudicationReceipt {
            adjudicator_id: "independent-reviewer".into(),
            authority_id: "review-board".into(),
            claim_sha256: sha256_hex(b"Claim one"),
            evidence_prefix_sha256: "prefix-1".into(),
            evidence_receipt_ref: "receipt-123".into(),
            adjudicated_at: "2026-11-29T00:00:00Z".into(),
            verdict: TruthVerdict::Supported,
        };
        assert_eq!(
            receipt.validate("Claim one", "prefix-1", Some("semantic-classifier")),
            Ok(())
        );
        assert_eq!(
            receipt.validate("Claim one", "prefix-2", Some("semantic-classifier")),
            Err(AdjudicationError::EvidencePrefixMismatch)
        );
        assert_eq!(
            receipt.validate("Claim one", "prefix-1", Some("review-board")),
            Err(AdjudicationError::AuthorityMatchesClassifier)
        );

        let mut same_adjudicator_as_classifier = receipt.clone();
        same_adjudicator_as_classifier.adjudicator_id = "semantic-classifier".into();
        assert_eq!(
            same_adjudicator_as_classifier.validate(
                "Claim one",
                "prefix-1",
                Some("semantic-classifier")
            ),
            Err(AdjudicationError::AdjudicatorMatchesClassifier)
        );
    }

    #[test]
    fn truth_adjudication_does_not_imply_decision_usability() {
        let truth = IndependentAdjudicationReceipt {
            adjudicator_id: "independent-reviewer".into(),
            authority_id: "review-board".into(),
            claim_sha256: sha256_hex(b"Water source is potable"),
            evidence_prefix_sha256: "prefix-1".into(),
            evidence_receipt_ref: "receipt-123".into(),
            adjudicated_at: "2026-11-29T00:00:00Z".into(),
            verdict: TruthVerdict::Supported,
        };
        truth
            .validate("Water source is potable", "prefix-1", Some("classifier-v1"))
            .unwrap();

        let usability = DecisionUsabilityAssessment {
            decision_scope_id: "municipal-drinking-water-release".into(),
            policy_id: "public-health-high-consequence-v1".into(),
            evidence_prefix_sha256: "prefix-1".into(),
            assessed_at: "2026-11-29T00:01:00Z".into(),
            state: DecisionUsabilityState::Insufficient,
            reason_code: "REQUIRED_CONTAMINANT_PANEL_MISSING".into(),
        };
        assert_eq!(
            usability.validate(
                "municipal-drinking-water-release",
                "public-health-high-consequence-v1",
                "prefix-1"
            ),
            Ok(())
        );
        assert_eq!(truth.verdict, TruthVerdict::Supported);
        assert_eq!(usability.state, DecisionUsabilityState::Insufficient);
    }

    #[test]
    fn decision_usability_is_decision_policy_and_prefix_scoped() {
        let assessment = DecisionUsabilityAssessment {
            decision_scope_id: "decision-water-safety".into(),
            policy_id: "high-consequence-v1".into(),
            evidence_prefix_sha256: "prefix-1".into(),
            assessed_at: "2026-11-29T00:00:00Z".into(),
            state: DecisionUsabilityState::Insufficient,
            reason_code: "COUNTEREVIDENCE_NOT_RESOLVED".into(),
        };
        assert_eq!(
            assessment.validate("decision-water-safety", "high-consequence-v1", "prefix-1"),
            Ok(())
        );
        assert_eq!(
            assessment.validate("decision-water-safety", "high-consequence-v1", "prefix-2"),
            Err(UsabilityError::EvidencePrefixMismatch)
        );
        assert_eq!(
            assessment.validate("another-decision", "high-consequence-v1", "prefix-1"),
            Err(UsabilityError::MissingDecisionScopeOrPolicy)
        );
    }

    #[test]
    fn same_origin_and_unknown_lineage_are_not_independent() {
        let a = SourceLineage {
            artifact_id: "a".into(),
            origin_family: Some("wire-service".into()),
            shared_dependencies: BTreeSet::new(),
        };
        let syndicated = SourceLineage {
            artifact_id: "b".into(),
            origin_family: Some("wire-service".into()),
            shared_dependencies: BTreeSet::new(),
        };
        let unknown = SourceLineage {
            artifact_id: "c".into(),
            origin_family: None,
            shared_dependencies: BTreeSet::new(),
        };
        assert_eq!(
            compare_source_families(&a, &syndicated),
            SourceFamilyRelation::SameKnownFamily
        );
        assert_eq!(
            compare_source_families(&a, &unknown),
            SourceFamilyRelation::Unknown
        );
        let other_family = SourceLineage {
            artifact_id: "d".into(),
            origin_family: Some("independent-journal".into()),
            shared_dependencies: BTreeSet::new(),
        };
        assert_eq!(
            compare_source_families(&a, &other_family),
            SourceFamilyRelation::DifferentKnownFamilies
        );
        let shared_dataset = SourceLineage {
            artifact_id: "e".into(),
            origin_family: Some("journal-two".into()),
            shared_dependencies: BTreeSet::from(["dataset-42".into()]),
        };
        let upstream_copy = SourceLineage {
            artifact_id: "f".into(),
            origin_family: Some("journal-three".into()),
            shared_dependencies: BTreeSet::from(["dataset-42".into()]),
        };
        assert_eq!(
            compare_source_families(&shared_dataset, &upstream_copy),
            SourceFamilyRelation::SharedKnownDependency
        );
    }

    #[test]
    fn correction_invalidates_transitive_dependents_but_preserves_other_branch() {
        let mut graph = DependencyGraph::default();
        graph.add_dependency("artifact-a", "claim-a").unwrap();
        graph.add_dependency("claim-a", "decision-a").unwrap();
        graph.add_dependency("artifact-b", "claim-b").unwrap();
        graph.add_node("decision-b").unwrap();
        graph.add_dependency("claim-b", "decision-b").unwrap();

        let invalidated = graph.invalidation_closure("artifact-a").unwrap();
        assert_eq!(
            invalidated,
            BTreeSet::from(["artifact-a".into(), "claim-a".into(), "decision-a".into()])
        );
        assert!(!invalidated.contains("claim-b"));
    }

    #[test]
    fn dependency_cycles_fail_closed() {
        let mut graph = DependencyGraph::default();
        graph.add_dependency("a", "b").unwrap();
        graph.add_dependency("b", "a").unwrap();
        assert_eq!(
            graph.invalidation_closure("a"),
            Err(GraphError::CycleDetected)
        );
    }

    #[test]
    fn mutation_impact_detects_missed_and_excess_invalidation() {
        let expected = ExpectedImpact {
            must_invalidate: BTreeSet::from(["claim-a".into(), "decision-a".into()]),
            must_preserve: BTreeSet::from(["claim-b".into()]),
        };
        let observed = BTreeSet::from(["claim-a".into(), "claim-b".into()]);
        let assessment = assess_mutation_impact(&expected, &observed);
        assert!(assessment.missing_invalidations.contains("decision-a"));
        assert!(assessment.preserved_objects_invalidated.contains("claim-b"));
        assert!(!assessment.is_exact());
    }

    #[test]
    fn reference_must_pass_and_noop_must_fail() {
        assert!(two_sided_inclusion_gate(true, false));
        assert!(!two_sided_inclusion_gate(false, false));
        assert!(!two_sided_inclusion_gate(true, true));
        assert!(!two_sided_inclusion_gate(false, true));
    }

    #[test]
    fn fixture_receipt_digest_is_deterministic() {
        let receipt = FixtureReceipt {
            fixture_id: "f1".into(),
            evaluator_version: "0.1".into(),
            candidate_id: "candidate-a".into(),
            outcomes: BTreeMap::from([
                ("integrity".into(), "pass".into()),
                ("lineage".into(), "unknown".into()),
            ]),
        };
        assert_eq!(receipt.digest().unwrap(), receipt.digest().unwrap());
    }
}
