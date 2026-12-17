// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! Shared, serialization-stable evidence-independence profile.
//!
//! This is the Symthaea-side wire contract for the opt-in Mycelix DKG
//! independence assessment. It keeps empirical evidence relations separate
//! from normative authority and internal cognitive/process metrics.
//!
//! A Sufficient result means only that the configured minimum number of
//! distinct, verified supporting origins has been met. It is not a truth
//! verdict. Refuting, mixed, contextual and unclear evidence remains visible.
//!
//! Origin IDs should be opaque stable references, not raw private payloads.
//! Consumers must authenticate the profile and verifier provenance before
//! relying on the asserted assessment.

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Bump only when the serialized profile contract changes incompatibly.
pub const EVIDENCE_INDEPENDENCE_SCHEMA_VERSION: u16 = 1;

/// Relation of an evidence item to the exact proposition being assessed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EvidenceRelation {
    Supports,
    Refutes,
    Mixed,
    Contextual,
    Unclear,
}

/// Completeness of the source-lineage inventory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LineageCoverage {
    Complete,
    Partial,
    Unknown,
}

/// Outcome of the configured independent-support threshold policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IndependenceDecision {
    /// The verified support-origin lower bound meets the required threshold.
    Sufficient,
    /// A verifier-authenticated upper bound is below the required threshold.
    Insufficient,
    /// Available evidence does not establish sufficiency or insufficiency.
    Indeterminate,
}

/// Authentication state of an optional upper-bound proof.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UpperBoundStatus {
    NotProvided,
    Verified,
    Unverified,
    Invalid,
}

/// Versioned cross-system assessment emitted by the Mycelix verifier adapter.
///
/// The vectors contain canonical origin IDs, deduplicated by the verifier.
/// One origin may appear in more than one relation set when distinct artifacts
/// from that origin have different relations to the proposition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceIndependenceProfile {
    pub schema_version: u16,
    /// Digest of the exact proposition whose evidence is assessed.
    pub claim_digest: String,
    /// Policy threshold, in distinct canonical supporting origins.
    pub minimum_supporting_origins: u32,
    /// Explicit lower-bound value from the Mycelix assessment; must equal the
    /// number of unique canonical supporting-origin IDs.
    pub verified_independent_origins_lower_bound: u32,
    pub canonical_supporting_origin_ids: Vec<String>,
    pub canonical_refuting_origin_ids: Vec<String>,
    pub canonical_mixed_origin_ids: Vec<String>,
    pub canonical_contextual_origin_ids: Vec<String>,
    pub canonical_unclear_origin_ids: Vec<String>,
    pub lineage_coverage: LineageCoverage,
    /// Present only after the upper-bound proof has been authenticated.
    pub possible_supporting_origins_upper_bound: Option<u32>,
    pub upper_bound_status: UpperBoundStatus,
    pub decision: IndependenceDecision,
    /// Opaque identity/version reference for the verifier implementation.
    pub verifier_profile_ref: Option<String>,
    /// Opaque identity/version reference for the policy that set the threshold.
    pub policy_profile_ref: Option<String>,
    pub unverified_assertion_count: u32,
    pub invalid_assertion_count: u32,
    pub unclear_relation_assertion_count: u32,
    pub duplicate_assertion_count: u32,
}

impl EvidenceIndependenceProfile {
    /// Validate internal consistency before storing or consuming this profile.
    ///
    /// This checks shape and decision invariants only. It does not authenticate
    /// signatures, origin lineage, claim binding or the verifier itself.
    pub fn validate(&self) -> Result<(), ProfileValidationError> {
        if self.schema_version != EVIDENCE_INDEPENDENCE_SCHEMA_VERSION {
            return Err(ProfileValidationError::UnsupportedSchemaVersion {
                got: self.schema_version,
                supported: EVIDENCE_INDEPENDENCE_SCHEMA_VERSION,
            });
        }
        if self.claim_digest.trim().is_empty() {
            return Err(ProfileValidationError::EmptyClaimDigest);
        }
        if self.minimum_supporting_origins == 0 {
            return Err(ProfileValidationError::ZeroRequiredOrigins);
        }

        validate_origin_ids("supporting", &self.canonical_supporting_origin_ids)?;
        let computed_lower = self.canonical_supporting_origin_ids.len() as u32;
        if self.verified_independent_origins_lower_bound != computed_lower {
            return Err(ProfileValidationError::LowerBoundCountMismatch {
                declared: self.verified_independent_origins_lower_bound,
                computed: computed_lower,
            });
        }
        validate_origin_ids("refuting", &self.canonical_refuting_origin_ids)?;
        validate_origin_ids("mixed", &self.canonical_mixed_origin_ids)?;
        validate_origin_ids("contextual", &self.canonical_contextual_origin_ids)?;
        validate_origin_ids("unclear", &self.canonical_unclear_origin_ids)?;

        match (self.upper_bound_status, self.possible_supporting_origins_upper_bound) {
            (UpperBoundStatus::Verified, Some(upper)) => {
                let lower = self.canonical_supporting_origin_ids.len() as u32;
                if upper < lower {
                    return Err(ProfileValidationError::UpperBoundBelowLowerBound { lower, upper });
                }
            }
            (UpperBoundStatus::Verified, None) => {
                return Err(ProfileValidationError::VerifiedBoundMissing);
            }
            (UpperBoundStatus::NotProvided, None)
            | (UpperBoundStatus::Unverified, None)
            | (UpperBoundStatus::Invalid, None) => {}
            (status, Some(_)) => {
                return Err(ProfileValidationError::UnauthenticatedBoundMustBeAbsent { status });
            }
        }

        let lower = self.canonical_supporting_origin_ids.len() as u32;
        match self.decision {
            IndependenceDecision::Sufficient => {
                if lower < self.minimum_supporting_origins {
                    return Err(ProfileValidationError::SufficientBelowThreshold {
                        lower,
                        required: self.minimum_supporting_origins,
                    });
                }
            }
            IndependenceDecision::Insufficient => {
                let upper = self.possible_supporting_origins_upper_bound
                    .ok_or(ProfileValidationError::InsufficientWithoutVerifiedBound)?;
                if self.upper_bound_status != UpperBoundStatus::Verified {
                    return Err(ProfileValidationError::InsufficientWithoutVerifiedBound);
                }
                if upper >= self.minimum_supporting_origins {
                    return Err(ProfileValidationError::UpperBoundDoesNotProveInsufficient {
                        upper,
                        required: self.minimum_supporting_origins,
                    });
                }
            }
            IndependenceDecision::Indeterminate => {}
        }
        Ok(())
    }
}

fn validate_origin_ids(
    relation: &'static str,
    ids: &[String],
) -> Result<(), ProfileValidationError> {
    let mut seen = BTreeSet::new();
    for id in ids {
        if id.trim().is_empty() {
            return Err(ProfileValidationError::EmptyOriginId { relation });
        }
        if !seen.insert(id) {
            return Err(ProfileValidationError::DuplicateOriginId { relation });
        }
    }
    Ok(())
}

/// Shape/invariant errors; these are not cryptographic verification failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProfileValidationError {
    UnsupportedSchemaVersion { got: u16, supported: u16 },
    EmptyClaimDigest,
    ZeroRequiredOrigins,
    LowerBoundCountMismatch { declared: u32, computed: u32 },
    EmptyOriginId { relation: &'static str },
    DuplicateOriginId { relation: &'static str },
    VerifiedBoundMissing,
    UnauthenticatedBoundMustBeAbsent { status: UpperBoundStatus },
    UpperBoundBelowLowerBound { lower: u32, upper: u32 },
    SufficientBelowThreshold { lower: u32, required: u32 },
    InsufficientWithoutVerifiedBound,
    UpperBoundDoesNotProveInsufficient { upper: u32, required: u32 },
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile() -> EvidenceIndependenceProfile {
        EvidenceIndependenceProfile {
            schema_version: EVIDENCE_INDEPENDENCE_SCHEMA_VERSION,
            claim_digest: "sha256:claim-1".into(),
            minimum_supporting_origins: 2,
            verified_independent_origins_lower_bound: 2,
            canonical_supporting_origin_ids: vec!["origin-a".into(), "origin-b".into()],
            canonical_refuting_origin_ids: vec!["counter-origin".into()],
            canonical_mixed_origin_ids: vec![],
            canonical_contextual_origin_ids: vec![],
            canonical_unclear_origin_ids: vec![],
            lineage_coverage: LineageCoverage::Partial,
            possible_supporting_origins_upper_bound: None,
            upper_bound_status: UpperBoundStatus::NotProvided,
            decision: IndependenceDecision::Sufficient,
            verifier_profile_ref: Some("verifier:v1".into()),
            policy_profile_ref: Some("policy:scientific:k2".into()),
            unverified_assertion_count: 0,
            invalid_assertion_count: 0,
            unclear_relation_assertion_count: 0,
            duplicate_assertion_count: 0,
        }
    }

    #[test]
    fn valid_profile_round_trips_as_json() {
        let p = profile();
        p.validate().unwrap();
        let encoded = serde_json::to_string(&p).unwrap();
        let decoded: EvidenceIndependenceProfile = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, p);
    }

    #[test]
    fn sufficient_support_does_not_erase_counterevidence() {
        let p = profile();
        p.validate().unwrap();
        assert_eq!(p.decision, IndependenceDecision::Sufficient);
        assert_eq!(p.canonical_supporting_origin_ids.len(), 2);
        assert_eq!(p.canonical_refuting_origin_ids, vec!["counter-origin".to_string()]);
    }

    #[test]
    fn invalid_upper_bound_is_not_serialized_as_a_usable_cap() {
        let mut p = profile();
        p.decision = IndependenceDecision::Indeterminate;
        p.canonical_supporting_origin_ids = vec!["origin-a".into()];
        p.verified_independent_origins_lower_bound = 1;
        p.upper_bound_status = UpperBoundStatus::Invalid;
        p.possible_supporting_origins_upper_bound = None;
        p.validate().unwrap();
    }

    #[test]
    fn unverified_upper_bound_is_not_serialized_as_a_usable_cap() {
        let mut p = profile();
        p.decision = IndependenceDecision::Indeterminate;
        p.canonical_supporting_origin_ids = vec!["origin-a".into()];
        p.verified_independent_origins_lower_bound = 1;
        p.upper_bound_status = UpperBoundStatus::Unverified;
        p.possible_supporting_origins_upper_bound = None;
        p.validate().unwrap();
    }

    #[test]
    fn insufficient_requires_a_verified_upper_bound_below_threshold() {
        let mut p = profile();
        p.decision = IndependenceDecision::Insufficient;
        p.canonical_supporting_origin_ids = vec!["origin-a".into()];
        p.verified_independent_origins_lower_bound = 1;
        p.upper_bound_status = UpperBoundStatus::Verified;
        p.possible_supporting_origins_upper_bound = Some(1);
        p.validate().unwrap();
    }

    #[test]
    fn unauthenticated_bound_cannot_force_insufficient() {
        let mut p = profile();
        p.decision = IndependenceDecision::Insufficient;
        p.canonical_supporting_origin_ids = vec!["origin-a".into()];
        p.verified_independent_origins_lower_bound = 1;
        p.upper_bound_status = UpperBoundStatus::Unverified;
        p.possible_supporting_origins_upper_bound = None;
        assert_eq!(
            p.validate(),
            Err(ProfileValidationError::InsufficientWithoutVerifiedBound)
        );
    }

    #[test]
    fn sufficient_requires_support_threshold_not_raw_attestations() {
        let mut p = profile();
        p.canonical_supporting_origin_ids = vec!["origin-a".into()];
        p.verified_independent_origins_lower_bound = 1;
        assert_eq!(
            p.validate(),
            Err(ProfileValidationError::SufficientBelowThreshold {
                lower: 1,
                required: 2
            })
        );
    }

    #[test]
    fn explicit_lower_bound_must_match_unique_origin_list() {
        let mut p = profile();
        p.verified_independent_origins_lower_bound = 3;
        assert_eq!(
            p.validate(),
            Err(ProfileValidationError::LowerBoundCountMismatch { declared: 3, computed: 2 })
        );
    }

    #[test]
    fn duplicate_canonical_support_origin_is_rejected() {
        let mut p = profile();
        p.canonical_supporting_origin_ids = vec!["origin-a".into(), "origin-a".into()];
        assert_eq!(
            p.validate(),
            Err(ProfileValidationError::DuplicateOriginId {
                relation: "supporting"
            })
        );
    }

    #[test]
    fn verified_upper_bound_cannot_be_below_support_lower_bound() {
        let mut p = profile();
        p.upper_bound_status = UpperBoundStatus::Verified;
        p.possible_supporting_origins_upper_bound = Some(1);
        assert_eq!(
            p.validate(),
            Err(ProfileValidationError::UpperBoundBelowLowerBound {
                lower: 2,
                upper: 1
            })
        );
    }

    #[test]
    fn empty_claim_digest_is_rejected() {
        let mut p = profile();
        p.claim_digest.clear();
        assert_eq!(p.validate(), Err(ProfileValidationError::EmptyClaimDigest));
    }
}
