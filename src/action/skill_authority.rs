// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! Composite host adapter for the read-only SAS-TB skill runtime.
//!
//! This module deliberately does not implement a second capability ledger,
//! issuer-key store, or input object store. It composes five independently
//! owned host services behind the runtime's QualificationAuthority contract:
//!
//! 1. trusted clock;
//! 2. authenticated invocation-context provider;
//! 3. canonical Verified Skill Artifact v1 verifier;
//! 4. host capability-grant ledger;
//! 5. immutable input-snapshot catalog.
//!
//! A production deployment must provide trusted implementations of all five
//! services. The interfaces below are not themselves proof that a service is
//! trustworthy. Test fixtures and in-memory maps are not production adapters.

use super::skill_runtime::{
    MAX_SKILL_DEPENDENCIES, QualificationAuthority, ReadOnlySkillGrant, SkillInputSnapshotVerificationV1,
    SkillInvocationV1, SkillOpenedFileIdentityV1, SkillQualificationReferenceV1, SkillRecipeV1,
    VerifiedSkillClaimsV1,
};
use std::sync::Arc;

/// Trusted wall-clock source owned by the host process or trusted time service.
pub trait SkillHostClock: Send + Sync {
    fn now_unix_ms(&self) -> Result<u64, String>;
}

/// Supplies principal, scope, dependency and manifest identities from host state.
///
/// Implementations must derive principal from the authenticated session, scope
/// from the host resource registry, and environment/input manifests from
/// attested immutable host state. They must not echo values from an agent
/// request. The composite adapter overwrites the returned timestamp with its
/// own trusted clock reading.
pub trait SkillInvocationContextSource: Send + Sync {
    fn resolve(
        &self,
        recipe: &SkillRecipeV1,
        grant: &ReadOnlySkillGrant,
    ) -> Result<SkillInvocationV1, String>;
}

/// Resolves and verifies canonical Verified Skill Artifact v1 bytes.
///
/// A production implementation must retrieve the exact artifact bytes from an
/// allowlisted registry, verify SHA-256 and issuer signature/key status against
/// a fresh trust snapshot, execute the canonical schema/lifecycle validators,
/// validate verifier/evaluator separation and revocation, and bind the
/// canonical procedure to the exact typed runtime recipe.
pub trait CanonicalSkillArtifactVerifier: Send + Sync {
    fn verify_canonical_artifact(
        &self,
        recipe: &SkillRecipeV1,
        reference: &SkillQualificationReferenceV1,
        now_unix_ms: u64,
    ) -> Result<VerifiedSkillClaimsV1, String>;
}

/// Host-owned capability ledger. The backing ledger should be append-only and
/// should verify the exact canonical grant bytes, authenticated principal,
/// resource scope, effect set, expiry and revocation epoch before authorizing.
pub trait SkillCapabilityGrantLedger: Send + Sync {
    fn authorize_read_only_grant(
        &self,
        recipe: &SkillRecipeV1,
        reference: &SkillQualificationReferenceV1,
        grant: &ReadOnlySkillGrant,
        invocation: &SkillInvocationV1,
    ) -> Result<String, String>;
}

/// Immutable input-snapshot catalog.
///
/// The implementation must resolve the declared snapshot manifest from trusted
/// host storage and verify the exact relative path, opened file identity and
/// BLAKE3 digest of observed bytes against the manifest. It must return a
/// durable verification-receipt digest. Merely hashing the caller's values is
/// not sufficient.
pub trait ImmutableSkillInputSnapshotCatalog: Send + Sync {
    fn verify_entry(
        &self,
        recipe: &SkillRecipeV1,
        invocation: &SkillInvocationV1,
        relative_path: &str,
        opened_file: &SkillOpenedFileIdentityV1,
        content_digest_blake3: &str,
    ) -> Result<SkillInputSnapshotVerificationV1, String>;
}

/// Production wiring seam that composes independently managed host services.
///
/// There is intentionally no default constructor backed by in-memory state.
/// A deployment must explicitly supply the real clock, authenticated context
/// provider, artifact verifier, capability ledger, and immutable snapshot
/// catalog. Each backing service can be tested and audited independently.
pub struct CompositeSkillQualificationAuthority {
    clock: Arc<dyn SkillHostClock>,
    context: Arc<dyn SkillInvocationContextSource>,
    artifacts: Arc<dyn CanonicalSkillArtifactVerifier>,
    capabilities: Arc<dyn SkillCapabilityGrantLedger>,
    snapshots: Arc<dyn ImmutableSkillInputSnapshotCatalog>,
}

impl CompositeSkillQualificationAuthority {
    pub fn new(
        clock: Arc<dyn SkillHostClock>,
        context: Arc<dyn SkillInvocationContextSource>,
        artifacts: Arc<dyn CanonicalSkillArtifactVerifier>,
        capabilities: Arc<dyn SkillCapabilityGrantLedger>,
        snapshots: Arc<dyn ImmutableSkillInputSnapshotCatalog>,
    ) -> Self {
        Self {
            clock,
            context,
            artifacts,
            capabilities,
            snapshots,
        }
    }
}

impl QualificationAuthority for CompositeSkillQualificationAuthority {
    fn resolve_invocation_context(
        &self,
        recipe: &SkillRecipeV1,
        grant: &ReadOnlySkillGrant,
    ) -> Result<SkillInvocationV1, String> {
        recipe.validate().map_err(|error| error.to_string())?;
        grant.validate()?;

        let mut context = self.context.resolve(recipe, grant)?;
        // Do not trust a time value supplied by the context provider. The
        // composite authority obtains a fresh timestamp from its clock.
        context.now_unix_ms = self.clock.now_unix_ms()?;
        validate_host_context(recipe, grant, &context)?;
        Ok(context)
    }

    fn current_time_unix_ms(&self) -> Result<u64, String> {
        self.clock.now_unix_ms()
    }

    fn verify(
        &self,
        recipe: &SkillRecipeV1,
        reference: &SkillQualificationReferenceV1,
        now_unix_ms: u64,
    ) -> Result<VerifiedSkillClaimsV1, String> {
        if reference.artifact_id.trim().is_empty()
            || reference.artifact_id.len() > 256
            || !is_lower_hex_digest(&reference.artifact_sha256)
        {
            return Err("canonical skill artifact reference is invalid".into());
        }

        let claims = self
            .artifacts
            .verify_canonical_artifact(recipe, reference, now_unix_ms)?;
        let expected_recipe_digest = recipe
            .recipe_digest()
            .map_err(|error| error.to_string())?;
        if claims.artifact_sha256 != reference.artifact_sha256 {
            return Err("canonical artifact verifier returned a different artifact digest".into());
        }
        if claims.recipe_digest_blake3 != expected_recipe_digest {
            return Err("canonical artifact verifier did not bind the exact typed recipe".into());
        }
        if !is_lower_hex_digest(&claims.test_harness_sha256)
            || !is_lower_hex_digest(&claims.verification_receipt_sha256)
            || !is_lower_hex_digest(&claims.qualification_policy_sha256)
            || claims.verifier_id.trim().is_empty()
            || claims.evaluator_identity.trim().is_empty()
        {
            return Err("canonical artifact verifier returned incomplete or malformed claims".into());
        }
        Ok(claims)
    }

    fn verify_input_snapshot_entry(
        &self,
        recipe: &SkillRecipeV1,
        invocation: &SkillInvocationV1,
        relative_path: &str,
        opened_file: &SkillOpenedFileIdentityV1,
        content_digest_blake3: &str,
    ) -> Result<SkillInputSnapshotVerificationV1, String> {
        if !is_lower_hex_digest(&invocation.input_snapshot_manifest_sha256)
            || !is_lower_hex_digest(content_digest_blake3)
            || relative_path.trim().is_empty()
            || relative_path.len() > 1024
        {
            return Err("input snapshot verification request is malformed".into());
        }

        let verification = self.snapshots.verify_entry(
            recipe,
            invocation,
            relative_path,
            opened_file,
            content_digest_blake3,
        )?;
        if verification.snapshot_manifest_sha256 != invocation.input_snapshot_manifest_sha256
            || !is_lower_hex_digest(&verification.manifest_entry_blake3)
            || !is_lower_hex_digest(&verification.verification_receipt_blake3)
        {
            return Err(
                "input snapshot catalog returned a mismatched manifest or invalid receipt".into(),
            );
        }
        Ok(verification)
    }

    fn authorize_read_only_grant(
        &self,
        recipe: &SkillRecipeV1,
        reference: &SkillQualificationReferenceV1,
        grant: &ReadOnlySkillGrant,
        invocation: &SkillInvocationV1,
    ) -> Result<String, String> {
        grant.validate()?;
        validate_host_context(recipe, grant, invocation)?;
        let receipt = self
            .capabilities
            .authorize_read_only_grant(recipe, reference, grant, invocation)?;
        if !is_lower_hex_digest(&receipt) {
            return Err("capability ledger returned an invalid authorization receipt digest".into());
        }
        Ok(receipt)
    }
}

fn validate_host_context(
    recipe: &SkillRecipeV1,
    grant: &ReadOnlySkillGrant,
    context: &SkillInvocationV1,
) -> Result<(), String> {
    if context.principal_id.trim().is_empty() || context.principal_id.len() > 256 {
        return Err("host context principal is empty or exceeds 256 bytes".into());
    }
    if context.scope_id.trim().is_empty()
        || context.scope_id.len() > 256
        || context.scope_id != recipe.scope_id
        || context.scope_id != grant.scope_id
    {
        return Err("host context scope does not match recipe and grant".into());
    }
    if !is_lower_hex_digest(&context.environment_manifest_sha256)
        || !is_lower_hex_digest(&context.input_snapshot_manifest_sha256)
    {
        return Err("host context environment or input snapshot manifest digest is invalid".into());
    }
    if context.current_dependencies.len() > MAX_SKILL_DEPENDENCIES
        || !dependency_pins_match(&recipe.dependencies, &context.current_dependencies)
    {
        return Err("host context dependency pins do not match the recipe".into());
    }
    if !context.current_phi.is_finite()
        || !(0.0..=1.0).contains(&context.current_phi)
        || context.current_phi * 1000.0 < grant.minimum_phi_milli as f64
    {
        return Err("host context Phi is invalid or below the grant threshold".into());
    }
    Ok(())
}

fn dependency_pins_match(
    expected: &[super::skill_runtime::SkillDependencyPin],
    actual: &[super::skill_runtime::SkillDependencyPin],
) -> bool {
    if expected.len() != actual.len() || actual.len() > MAX_SKILL_DEPENDENCIES {
        return false;
    }
    let mut expected = expected.to_vec();
    let mut actual = actual.to_vec();
    expected.sort();
    actual.sort();
    expected == actual
}

fn is_lower_hex_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FixedClock(u64);
    impl SkillHostClock for FixedClock {
        fn now_unix_ms(&self) -> Result<u64, String> {
            Ok(self.0)
        }
    }

    #[test]
    fn digest_validator_rejects_uppercase_and_wrong_length() {
        assert!(is_lower_hex_digest(&"a".repeat(64)));
        assert!(!is_lower_hex_digest(&"A".repeat(64)));
        assert!(!is_lower_hex_digest(&"a".repeat(63)));
    }

    #[test]
    fn host_clock_is_a_distinct_authority_service() {
        let clock = FixedClock(42);
        assert_eq!(clock.now_unix_ms().unwrap(), 42);
    }
}
