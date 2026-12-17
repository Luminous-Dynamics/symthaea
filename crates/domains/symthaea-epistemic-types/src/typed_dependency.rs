// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! Consumer-side wire contract for Mycelix ORSE-18 typed dependency assessments.
//!
//! This DTO is separate from OIRB EvidenceIndependenceProfile v1. OIRB owns
//! canonical-origin and evidence-polarity assessment; ORSE-18 adds
//! claim-specific typed dependency qualification. Structural validation does
//! not authenticate signatures, establish empirical truth, infer statistical
//! correlation, grant authority, or authorize actions.

use crate::evidence_independence::{
    EvidenceIndependenceProfile, EVIDENCE_INDEPENDENCE_SCHEMA_VERSION,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const TYPED_DEPENDENCY_ASSESSMENT_SCHEMA_VERSION: u16 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureMode {
    MeasurementValue,
    Calibration,
    Transformation,
    CommonCause,
    Timebase,
    Integrity,
    Availability,
    Custody,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TypedDependencyDecision {
    Sufficient,
    Insufficient,
    Indeterminate,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IndependentSetSearch {
    pub selected_origin_ids: Vec<String>,
    pub exact: bool,
    pub explored_nodes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConflictPair {
    pub left_origin_id: String,
    pub right_origin_id: String,
    pub shared_failure_modes: BTreeSet<FailureMode>,
    pub shared_dependency_node_ids: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SharedDependency {
    pub failure_mode: FailureMode,
    pub dependency_node_id: String,
    pub canonical_origin_ids: Vec<String>,
}

/// Wire DTO for Mycelix dkg::TypedDependencyAssessment. Platform-sized usize
/// counters are represented as u64 for a stable cross-platform JSON contract.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TypedDependencyAssessment {
    pub schema_version: u16,
    pub claim_digest: String,
    pub claim_profile_id: String,
    pub claim_class: String,
    pub required_failure_modes: BTreeSet<FailureMode>,
    pub minimum_independent_origins: u64,
    pub supporting_origin_count: u64,
    pub independent_origin_count_lower_bound: u64,
    pub possible_independent_origin_count_upper_bound: Option<u64>,
    pub decision: TypedDependencyDecision,
    pub independent_set: IndependentSetSearch,
    pub unresolved_origin_ids: Vec<String>,
    pub per_mode_independent_origin_lower_bounds: BTreeMap<FailureMode, u64>,
    pub shared_dependencies: Vec<SharedDependency>,
    pub conflict_pairs: Vec<ConflictPair>,
    pub verified_edge_count: u64,
    pub unverified_edge_count: u64,
    pub out_of_scope_edge_count: u64,
    pub partially_resolved_edge_count: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypedDependencyProfileError {
    UnsupportedSchemaVersion,
    InvalidBaseProfile,
    ClaimDigestMismatch,
    EmptyClaimProfile,
    EmptyRequiredFailureModes,
    ThresholdBelowOirbMinimum,
    SupportingOriginCountMismatch,
    LowerBoundExceedsSupportingCount,
    IndependentSetCountMismatch,
    InvalidOriginIdentifier,
    UnknownOriginIdentifier,
    SelectedConflictingOrigins,
    InvalidConflictPair,
    InvalidSharedDependency,
    InvalidPerModeLowerBound,
    UpperBoundBelowLowerBound,
    InconsistentDecision,
}

impl std::fmt::Display for TypedDependencyProfileError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for TypedDependencyProfileError {}

impl TypedDependencyAssessment {
    /// Validate structure and exact claim binding against OIRB v1.
    ///
    /// Call only after the enclosing Mycelix receipt, verifier identity,
    /// policy, graph and evidence references have been authenticated.
    pub fn validate_against(
        &self,
        profile: &EvidenceIndependenceProfile,
    ) -> Result<(), TypedDependencyProfileError> {
        profile
            .validate()
            .map_err(|_| TypedDependencyProfileError::InvalidBaseProfile)?;

        if self.schema_version != TYPED_DEPENDENCY_ASSESSMENT_SCHEMA_VERSION {
            return Err(TypedDependencyProfileError::UnsupportedSchemaVersion);
        }
        if self.claim_digest.trim().is_empty() || self.claim_digest != profile.claim_digest {
            return Err(TypedDependencyProfileError::ClaimDigestMismatch);
        }
        if self.claim_profile_id.trim().is_empty() || self.claim_class.trim().is_empty() {
            return Err(TypedDependencyProfileError::EmptyClaimProfile);
        }
        if self.required_failure_modes.is_empty() {
            return Err(TypedDependencyProfileError::EmptyRequiredFailureModes);
        }
        if self.minimum_independent_origins < u64::from(profile.minimum_supporting_origins) {
            return Err(TypedDependencyProfileError::ThresholdBelowOirbMinimum);
        }

        let supporting: BTreeSet<&str> = profile
            .canonical_supporting_origin_ids
            .iter()
            .map(String::as_str)
            .collect();
        if self.supporting_origin_count != supporting.len() as u64 {
            return Err(TypedDependencyProfileError::SupportingOriginCountMismatch);
        }
        if self.independent_origin_count_lower_bound > self.supporting_origin_count {
            return Err(TypedDependencyProfileError::LowerBoundExceedsSupportingCount);
        }

        validate_unique_nonempty_ids(&self.independent_set.selected_origin_ids)?;
        validate_unique_nonempty_ids(&self.unresolved_origin_ids)?;
        let selected: BTreeSet<&str> = self
            .independent_set
            .selected_origin_ids
            .iter()
            .map(String::as_str)
            .collect();
        if self.independent_set.selected_origin_ids.len() as u64
            != self.independent_origin_count_lower_bound
        {
            return Err(TypedDependencyProfileError::IndependentSetCountMismatch);
        }
        if selected.iter().any(|origin| !supporting.contains(origin)) {
            return Err(TypedDependencyProfileError::UnknownOriginIdentifier);
        }
        if self
            .unresolved_origin_ids
            .iter()
            .any(|origin| !supporting.contains(origin.as_str()))
        {
            return Err(TypedDependencyProfileError::UnknownOriginIdentifier);
        }

        let mut conflict_pairs = BTreeSet::new();
        for pair in &self.conflict_pairs {
            if pair.left_origin_id.trim().is_empty()
                || pair.right_origin_id.trim().is_empty()
                || pair.left_origin_id.as_str() >= pair.right_origin_id.as_str()
                || pair.shared_failure_modes.is_empty()
                || pair.shared_dependency_node_ids.is_empty()
                || !pair
                    .shared_failure_modes
                    .iter()
                    .all(|mode| self.required_failure_modes.contains(mode))
            {
                return Err(TypedDependencyProfileError::InvalidConflictPair);
            }
            if !supporting.contains(pair.left_origin_id.as_str())
                || !supporting.contains(pair.right_origin_id.as_str())
            {
                return Err(TypedDependencyProfileError::UnknownOriginIdentifier);
            }
            validate_unique_nonempty_ids(&pair.shared_dependency_node_ids)?;
            if !conflict_pairs.insert((
                pair.left_origin_id.as_str(),
                pair.right_origin_id.as_str(),
            )) {
                return Err(TypedDependencyProfileError::InvalidConflictPair);
            }
            if selected.contains(pair.left_origin_id.as_str())
                && selected.contains(pair.right_origin_id.as_str())
            {
                return Err(TypedDependencyProfileError::SelectedConflictingOrigins);
            }
        }

        let mut shared_keys = BTreeSet::new();
        for dependency in &self.shared_dependencies {
            if dependency.dependency_node_id.trim().is_empty()
                || !self.required_failure_modes.contains(&dependency.failure_mode)
                || dependency.canonical_origin_ids.len() < 2
            {
                return Err(TypedDependencyProfileError::InvalidSharedDependency);
            }
            validate_unique_nonempty_ids(&dependency.canonical_origin_ids)?;
            if dependency
                .canonical_origin_ids
                .iter()
                .any(|origin| !supporting.contains(origin.as_str()))
            {
                return Err(TypedDependencyProfileError::UnknownOriginIdentifier);
            }
            if !shared_keys.insert((
                dependency.failure_mode,
                dependency.dependency_node_id.as_str(),
            )) {
                return Err(TypedDependencyProfileError::InvalidSharedDependency);
            }
        }

        if self.per_mode_independent_origin_lower_bounds.len()
            != self.required_failure_modes.len()
        {
            return Err(TypedDependencyProfileError::InvalidPerModeLowerBound);
        }
        for (mode, lower) in &self.per_mode_independent_origin_lower_bounds {
            if !self.required_failure_modes.contains(mode) || *lower > self.supporting_origin_count {
                return Err(TypedDependencyProfileError::InvalidPerModeLowerBound);
            }
        }
        if self
            .unresolved_origin_ids
            .iter()
            .any(|origin| selected.contains(origin.as_str()))
        {
            return Err(TypedDependencyProfileError::UnknownOriginIdentifier);
        }

        if self
            .possible_independent_origin_count_upper_bound
            .is_some_and(|upper| upper < self.independent_origin_count_lower_bound)
        {
            return Err(TypedDependencyProfileError::UpperBoundBelowLowerBound);
        }

        let lower = self.independent_origin_count_lower_bound;
        let threshold = self.minimum_independent_origins;
        match self.decision {
            TypedDependencyDecision::Sufficient if lower >= threshold => {}
            TypedDependencyDecision::Insufficient
                if self
                    .possible_independent_origin_count_upper_bound
                    .is_some_and(|upper| upper < threshold) => {}
            TypedDependencyDecision::Indeterminate
                if lower < threshold
                    && !self
                        .possible_independent_origin_count_upper_bound
                        .is_some_and(|upper| upper < threshold) => {}
            _ => return Err(TypedDependencyProfileError::InconsistentDecision),
        }

        Ok(())
    }
}

fn validate_unique_nonempty_ids(ids: &[String]) -> Result<(), TypedDependencyProfileError> {
    let mut seen = BTreeSet::new();
    for id in ids {
        if id.trim().is_empty() || !seen.insert(id.as_str()) {
            return Err(TypedDependencyProfileError::InvalidOriginIdentifier);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evidence_independence::{
        AssertionVerificationStatus, EvidenceAssertionReceipt, EvidenceRelation,
        IndependenceDecision, LineageCoverage, UpperBoundStatus,
    };

    fn profile() -> EvidenceIndependenceProfile {
        let origins = ["origin-a", "origin-b"];
        let receipts = origins
            .iter()
            .enumerate()
            .map(|(index, origin)| EvidenceAssertionReceipt {
                assertion_id: format!("assertion-{index}"),
                asserted_origin_id: format!("asserted-{origin}"),
                evidence_ref: format!("urn:evidence:{origin}"),
                lineage_proof_ref: Some(format!("urn:lineage:{origin}")),
                verification_status: AssertionVerificationStatus::Verified,
                canonical_origin_id: Some((*origin).to_string()),
                relation: Some(EvidenceRelation::Supports),
            })
            .collect();
        EvidenceIndependenceProfile {
            schema_version: EVIDENCE_INDEPENDENCE_SCHEMA_VERSION,
            claim_digest: "sha256:claim-1".into(),
            minimum_supporting_origins: 2,
            verified_independent_origins_lower_bound: 2,
            canonical_supporting_origin_ids: origins.iter().map(|x| (*x).to_string()).collect(),
            canonical_refuting_origin_ids: Vec::new(),
            canonical_mixed_origin_ids: Vec::new(),
            canonical_contextual_origin_ids: Vec::new(),
            canonical_unclear_origin_ids: Vec::new(),
            evidence_assertions: receipts,
            lineage_coverage: LineageCoverage::Complete,
            possible_supporting_origins_upper_bound: Some(2),
            upper_bound_status: UpperBoundStatus::Verified,
            decision: IndependenceDecision::Sufficient,
            verifier_profile_ref: Some("urn:verifier:mycelix-oirb-v05".into()),
            policy_profile_ref: Some("urn:policy:claim-1".into()),
            unverified_assertion_count: 0,
            invalid_assertion_count: 0,
            unclear_relation_assertion_count: 0,
            duplicate_assertion_count: 0,
        }
    }

    fn assessment() -> TypedDependencyAssessment {
        TypedDependencyAssessment {
            schema_version: TYPED_DEPENDENCY_ASSESSMENT_SCHEMA_VERSION,
            claim_digest: "sha256:claim-1".into(),
            claim_profile_id: "urn:claim-profile:static-temperature".into(),
            claim_class: "static_scalar_measurement".into(),
            required_failure_modes: [FailureMode::MeasurementValue].into_iter().collect(),
            minimum_independent_origins: 2,
            supporting_origin_count: 2,
            independent_origin_count_lower_bound: 2,
            possible_independent_origin_count_upper_bound: Some(2),
            decision: TypedDependencyDecision::Sufficient,
            independent_set: IndependentSetSearch {
                selected_origin_ids: vec!["origin-a".into(), "origin-b".into()],
                exact: true,
                explored_nodes: 7,
            },
            unresolved_origin_ids: Vec::new(),
            per_mode_independent_origin_lower_bounds: [
                (FailureMode::MeasurementValue, 2),
            ].into_iter().collect(),
            shared_dependencies: Vec::new(),
            conflict_pairs: Vec::new(),
            verified_edge_count: 2,
            unverified_edge_count: 0,
            out_of_scope_edge_count: 0,
            partially_resolved_edge_count: 0,
        }
    }

    #[test]
    fn valid_typed_assessment_matches_exact_oirb_claim() {
        assert!(assessment().validate_against(&profile()).is_ok());
    }

    #[test]
    fn claim_digest_mismatch_is_rejected() {
        let mut item = assessment();
        item.claim_digest = "sha256:other".into();
        assert_eq!(
            item.validate_against(&profile()),
            Err(TypedDependencyProfileError::ClaimDigestMismatch)
        );
    }

    #[test]
    fn typed_threshold_cannot_weaken_oirb_threshold() {
        let mut item = assessment();
        item.minimum_independent_origins = 1;
        assert_eq!(
            item.validate_against(&profile()),
            Err(TypedDependencyProfileError::ThresholdBelowOirbMinimum)
        );
    }

    #[test]
    fn selected_origins_cannot_include_a_conflict_pair() {
        let mut item = assessment();
        item.conflict_pairs.push(ConflictPair {
            left_origin_id: "origin-a".into(),
            right_origin_id: "origin-b".into(),
            shared_failure_modes: [FailureMode::MeasurementValue].into_iter().collect(),
            shared_dependency_node_ids: vec!["shared-sensor".into()],
        });
        assert_eq!(
            item.validate_against(&profile()),
            Err(TypedDependencyProfileError::SelectedConflictingOrigins)
        );
    }

    #[test]
    fn unresolved_origins_cannot_be_fabricated() {
        let mut item = assessment();
        item.unresolved_origin_ids.push("origin-z".into());
        assert_eq!(
            item.validate_against(&profile()),
            Err(TypedDependencyProfileError::UnknownOriginIdentifier)
        );
    }

    #[test]
    fn insufficient_requires_a_proven_upper_bound_below_threshold() {
        let mut item = assessment();
        item.decision = TypedDependencyDecision::Insufficient;
        item.independent_origin_count_lower_bound = 1;
        item.independent_set.selected_origin_ids.pop();
        item.possible_independent_origin_count_upper_bound = None;
        assert_eq!(
            item.validate_against(&profile()),
            Err(TypedDependencyProfileError::InconsistentDecision)
        );
    }

    #[test]
    fn indeterminate_preserves_a_wider_upper_bound() {
        let mut item = assessment();
        item.minimum_independent_origins = 3;
        item.decision = TypedDependencyDecision::Indeterminate;
        item.possible_independent_origin_count_upper_bound = Some(3);
        assert!(item.validate_against(&profile()).is_ok());
    }

    #[test]
    fn per_mode_lower_bounds_must_cover_every_required_dimension() {
        let mut item = assessment();
        item.required_failure_modes.insert(FailureMode::Availability);
        assert_eq!(
            item.validate_against(&profile()),
            Err(TypedDependencyProfileError::InvalidPerModeLowerBound)
        );
    }

    #[test]
    fn selected_and_unresolved_origins_must_be_disjoint() {
        let mut item = assessment();
        item.unresolved_origin_ids.push("origin-a".into());
        assert_eq!(
            item.validate_against(&profile()),
            Err(TypedDependencyProfileError::UnknownOriginIdentifier)
        );
    }

    #[test]
    fn json_wire_names_match_mycelix() {
        let value = serde_json::to_value(assessment()).unwrap();
        assert_eq!(value["decision"], "sufficient");
        assert_eq!(value["required_failure_modes"][0], "measurement_value");
        let decoded: TypedDependencyAssessment = serde_json::from_value(value).unwrap();
        assert!(decoded.validate_against(&profile()).is_ok());
    }

    #[test]
    fn non_exact_search_is_allowed_as_a_lower_bound() {
        let mut item = assessment();
        item.independent_set.exact = false;
        item.independent_set.explored_nodes = 2;
        assert!(item.validate_against(&profile()).is_ok());
    }
}
