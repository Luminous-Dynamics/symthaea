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
    MAX_SKILL_DEPENDENCIES, MAX_SKILL_FILE_BYTES, QualificationAuthority, ReadOnlySkillGrant,
    ReadOnlySkillStep, SkillInputSnapshotVerificationV1, SkillInvocationV1,
    SkillOpenedFileIdentityV1, SkillQualificationReferenceV1, SkillRecipeV1, VerifiedSkillClaimsV1,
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
        _now_unix_ms: u64,
    ) -> Result<VerifiedSkillClaimsV1, String> {
        if reference.artifact_id.trim().is_empty()
            || reference.artifact_id.len() > 256
            || !is_lower_hex_digest(&reference.artifact_sha256)
        {
            return Err("canonical skill artifact reference is invalid".into());
        }

        // Do not trust the timestamp argument, even from an internal caller.
        // The canonical artifact verifier receives a fresh host-clock reading.
        let trusted_now_unix_ms = self.clock.now_unix_ms()?;
        let claims = self
            .artifacts
            .verify_canonical_artifact(recipe, reference, trusted_now_unix_ms)?;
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
            || opened_file.size > MAX_SKILL_FILE_BYTES
            || matches!(opened_file.link_count, Some(link_count) if link_count != 1)
            || !recipe.steps.iter().any(|step| match step {
                ReadOnlySkillStep::ReadFile { path } => path.as_str() == relative_path,
            })
        {
            return Err("input snapshot verification request is malformed, unrequested or unsafe".into());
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
    use crate::action::skill_runtime::ReadOnlySkillStep;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct FixedClock(u64);
    impl SkillHostClock for FixedClock {
        fn now_unix_ms(&self) -> Result<u64, String> {
            Ok(self.0)
        }
    }

    struct StaticContextSource(SkillInvocationV1);
    impl SkillInvocationContextSource for StaticContextSource {
        fn resolve(
            &self,
            _recipe: &SkillRecipeV1,
            _grant: &ReadOnlySkillGrant,
        ) -> Result<SkillInvocationV1, String> {
            Ok(self.0.clone())
        }
    }

    struct StaticArtifactVerifier;
    impl CanonicalSkillArtifactVerifier for StaticArtifactVerifier {
        fn verify_canonical_artifact(
            &self,
            recipe: &SkillRecipeV1,
            reference: &SkillQualificationReferenceV1,
            now_unix_ms: u64,
        ) -> Result<VerifiedSkillClaimsV1, String> {
            if now_unix_ms != 42 {
                return Err("fixture verifier did not receive trusted host time".into());
            }
            Ok(VerifiedSkillClaimsV1 {
                artifact_sha256: reference.artifact_sha256.clone(),
                recipe_digest_blake3: recipe.recipe_digest().map_err(|e| e.to_string())?,
                test_harness_sha256: "b".repeat(64),
                verifier_id: "independent-verifier".into(),
                verification_receipt_sha256: "c".repeat(64),
                qualification_policy_sha256: "d".repeat(64),
                evaluator_identity: "independent-evaluator".into(),
            })
        }
    }

    struct StaticCapabilityLedger;
    impl SkillCapabilityGrantLedger for StaticCapabilityLedger {
        fn authorize_read_only_grant(
            &self,
            _recipe: &SkillRecipeV1,
            _reference: &SkillQualificationReferenceV1,
            _grant: &ReadOnlySkillGrant,
            _invocation: &SkillInvocationV1,
        ) -> Result<String, String> {
            Ok("e".repeat(64))
        }
    }

    struct StaticInputSnapshotCatalog;
    impl ImmutableSkillInputSnapshotCatalog for StaticInputSnapshotCatalog {
        fn verify_entry(
            &self,
            _recipe: &SkillRecipeV1,
            invocation: &SkillInvocationV1,
            _relative_path: &str,
            _opened_file: &SkillOpenedFileIdentityV1,
            _content_digest_blake3: &str,
        ) -> Result<SkillInputSnapshotVerificationV1, String> {
            Ok(SkillInputSnapshotVerificationV1 {
                snapshot_manifest_sha256: invocation.input_snapshot_manifest_sha256.clone(),
                manifest_entry_blake3: "f".repeat(64),
                verification_receipt_blake3: "a".repeat(64),
            })
        }
    }

    /// Counts catalog calls so preflight rejection tests prove the trusted
    /// catalog was not consulted for an invalid request.
    struct CountingInputSnapshotCatalog {
        calls: Arc<AtomicUsize>,
        response_manifest_sha256: String,
        manifest_entry_blake3: String,
        verification_receipt_blake3: String,
    }

    impl ImmutableSkillInputSnapshotCatalog for CountingInputSnapshotCatalog {
        fn verify_entry(
            &self,
            _recipe: &SkillRecipeV1,
            _invocation: &SkillInvocationV1,
            _relative_path: &str,
            _opened_file: &SkillOpenedFileIdentityV1,
            _content_digest_blake3: &str,
        ) -> Result<SkillInputSnapshotVerificationV1, String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(SkillInputSnapshotVerificationV1 {
                snapshot_manifest_sha256: self.response_manifest_sha256.clone(),
                manifest_entry_blake3: self.manifest_entry_blake3.clone(),
                verification_receipt_blake3: self.verification_receipt_blake3.clone(),
            })
        }
    }

    struct InvalidReceiptCapabilityLedger;
    impl SkillCapabilityGrantLedger for InvalidReceiptCapabilityLedger {
        fn authorize_read_only_grant(
            &self,
            _recipe: &SkillRecipeV1,
            _reference: &SkillQualificationReferenceV1,
            _grant: &ReadOnlySkillGrant,
            _invocation: &SkillInvocationV1,
        ) -> Result<String, String> {
            Ok("not-a-digest".into())
        }
    }

    fn fixture_recipe() -> SkillRecipeV1 {
        SkillRecipeV1 {
            schema_version: 1,
            skill_id: "skill-fixture".into(),
            purpose: "read one fixture dataset".into(),
            scope_id: "scope-fixture".into(),
            dependencies: vec![],
            steps: vec![ReadOnlySkillStep::ReadFile {
                path: "inputs/data.csv".into(),
            }],
        }
    }

    fn fixture_grant() -> ReadOnlySkillGrant {
        ReadOnlySkillGrant {
            grant_id: "grant-fixture".into(),
            grant_sha256: "1".repeat(64),
            scope_id: "scope-fixture".into(),
            allowed_read_prefixes: vec!["inputs".into()],
            max_steps: 1,
            max_file_bytes: 1024,
            max_total_output_bytes: 1024,
            minimum_phi_milli: 500,
        }
    }

    fn fixture_context() -> SkillInvocationV1 {
        SkillInvocationV1 {
            principal_id: "authenticated-principal".into(),
            scope_id: "scope-fixture".into(),
            current_dependencies: vec![],
            environment_manifest_sha256: "2".repeat(64),
            input_snapshot_manifest_sha256: "3".repeat(64),
            // This value is intentionally wrong; the composite adapter must
            // replace it with the trusted clock's value.
            now_unix_ms: 1,
            current_phi: 0.9,
        }
    }

    fn fixture_authority_with_backends(
        capabilities: Arc<dyn SkillCapabilityGrantLedger>,
        snapshots: Arc<dyn ImmutableSkillInputSnapshotCatalog>,
    ) -> CompositeSkillQualificationAuthority {
        CompositeSkillQualificationAuthority::new(
            Arc::new(FixedClock(42)),
            Arc::new(StaticContextSource(fixture_context())),
            Arc::new(StaticArtifactVerifier),
            capabilities,
            snapshots,
        )
    }

    fn fixture_authority() -> CompositeSkillQualificationAuthority {
        fixture_authority_with_backends(
            Arc::new(StaticCapabilityLedger),
            Arc::new(StaticInputSnapshotCatalog),
        )
    }

    #[test]
    fn composite_authority_uses_host_clock_and_binds_all_five_services() {
        let authority = fixture_authority();
        let recipe = fixture_recipe();
        let grant = fixture_grant();
        let reference = SkillQualificationReferenceV1 {
            artifact_id: "artifact-fixture".into(),
            artifact_sha256: "4".repeat(64),
        };

        let context = authority
            .resolve_invocation_context(&recipe, &grant)
            .unwrap();
        assert_eq!(context.now_unix_ms, 42);
        assert_eq!(authority.current_time_unix_ms().unwrap(), 42);
        assert_eq!(context.principal_id, "authenticated-principal");

        // A deliberately stale caller timestamp is ignored; the verifier
        // receives the trusted clock value supplied by the composite adapter.
        let claims = authority.verify(&recipe, &reference, 1).unwrap();
        assert_eq!(claims.artifact_sha256, reference.artifact_sha256);
        assert_eq!(
            claims.recipe_digest_blake3,
            recipe.recipe_digest().unwrap()
        );

        let grant_receipt = authority
            .authorize_read_only_grant(&recipe, &reference, &grant, &context)
            .unwrap();
        assert_eq!(grant_receipt, "e".repeat(64));

        let snapshot = authority
            .verify_input_snapshot_entry(
                &recipe,
                &context,
                "inputs/data.csv",
                &SkillOpenedFileIdentityV1 {
                    size: 12,
                    device: Some(1),
                    inode: Some(2),
                    link_count: Some(1),
                    uid: Some(1000),
                    mode: Some(0o100400),
                    mtime_seconds: Some(10),
                    mtime_nanoseconds: Some(0),
                },
                &"5".repeat(64),
            )
            .unwrap();
        assert_eq!(
            snapshot.snapshot_manifest_sha256,
            context.input_snapshot_manifest_sha256
        );
        assert_eq!(snapshot.manifest_entry_blake3, "f".repeat(64));
        assert_eq!(snapshot.verification_receipt_blake3, "a".repeat(64));
    }

    #[test]
    fn snapshot_catalog_is_not_called_for_unrequested_or_hard_linked_objects() {
        let calls = Arc::new(AtomicUsize::new(0));
        let authority = fixture_authority_with_backends(
            Arc::new(StaticCapabilityLedger),
            Arc::new(CountingInputSnapshotCatalog {
                calls: Arc::clone(&calls),
                response_manifest_sha256: "3".repeat(64),
                manifest_entry_blake3: "f".repeat(64),
                verification_receipt_blake3: "a".repeat(64),
            }),
        );
        let recipe = fixture_recipe();
        let grant = fixture_grant();
        let context = authority
            .resolve_invocation_context(&recipe, &grant)
            .unwrap();
        let linked = SkillOpenedFileIdentityV1 {
            size: 12,
            device: Some(1),
            inode: Some(2),
            link_count: Some(2),
            uid: Some(1000),
            mode: Some(0o100400),
            mtime_seconds: Some(10),
            mtime_nanoseconds: Some(0),
        };

        assert!(authority
            .verify_input_snapshot_entry(
                &recipe,
                &context,
                "inputs/data.csv",
                &linked,
                &"5".repeat(64),
            )
            .is_err());
        assert!(authority
            .verify_input_snapshot_entry(
                &recipe,
                &context,
                "inputs/not-in-recipe.csv",
                &SkillOpenedFileIdentityV1 {
                    link_count: Some(1),
                    ..linked
                },
                &"5".repeat(64),
            )
            .is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn snapshot_catalog_is_called_once_for_a_valid_entry() {
        let calls = Arc::new(AtomicUsize::new(0));
        let authority = fixture_authority_with_backends(
            Arc::new(StaticCapabilityLedger),
            Arc::new(CountingInputSnapshotCatalog {
                calls: Arc::clone(&calls),
                response_manifest_sha256: "3".repeat(64),
                manifest_entry_blake3: "f".repeat(64),
                verification_receipt_blake3: "a".repeat(64),
            }),
        );
        let recipe = fixture_recipe();
        let context = authority
            .resolve_invocation_context(&recipe, &fixture_grant())
            .unwrap();

        let verification = authority
            .verify_input_snapshot_entry(
                &recipe,
                &context,
                "inputs/data.csv",
                &SkillOpenedFileIdentityV1 {
                    size: 12,
                    device: Some(1),
                    inode: Some(2),
                    link_count: Some(1),
                    uid: Some(1000),
                    mode: Some(0o100400),
                    mtime_seconds: Some(10),
                    mtime_nanoseconds: Some(0),
                },
                &"5".repeat(64),
            )
            .unwrap();

        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            verification.snapshot_manifest_sha256,
            context.input_snapshot_manifest_sha256
        );
    }

    #[test]
    fn snapshot_catalog_manifest_substitution_is_rejected_after_lookup() {
        let calls = Arc::new(AtomicUsize::new(0));
        let authority = fixture_authority_with_backends(
            Arc::new(StaticCapabilityLedger),
            Arc::new(CountingInputSnapshotCatalog {
                calls: Arc::clone(&calls),
                response_manifest_sha256: "9".repeat(64),
                manifest_entry_blake3: "f".repeat(64),
                verification_receipt_blake3: "a".repeat(64),
            }),
        );
        let recipe = fixture_recipe();
        let context = authority
            .resolve_invocation_context(&recipe, &fixture_grant())
            .unwrap();

        assert!(authority
            .verify_input_snapshot_entry(
                &recipe,
                &context,
                "inputs/data.csv",
                &SkillOpenedFileIdentityV1 {
                    size: 12,
                    device: Some(1),
                    inode: Some(2),
                    link_count: Some(1),
                    uid: Some(1000),
                    mode: Some(0o100400),
                    mtime_seconds: Some(10),
                    mtime_nanoseconds: Some(0),
                },
                &"5".repeat(64),
            )
            .is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn capability_ledger_malformed_receipt_is_rejected() {
        let authority = fixture_authority_with_backends(
            Arc::new(InvalidReceiptCapabilityLedger),
            Arc::new(StaticInputSnapshotCatalog),
        );
        let recipe = fixture_recipe();
        let grant = fixture_grant();
        let context = authority
            .resolve_invocation_context(&recipe, &grant)
            .unwrap();
        let reference = SkillQualificationReferenceV1 {
            artifact_id: "artifact-fixture".into(),
            artifact_sha256: "4".repeat(64),
        };

        assert!(authority
            .authorize_read_only_grant(&recipe, &reference, &grant, &context)
            .is_err());
    }

    #[test]
    fn composite_authority_rejects_mismatched_recipe_scope() {
        let authority = fixture_authority();
        let mut recipe = fixture_recipe();
        recipe.scope_id = "other-scope".into();
        assert!(authority
            .resolve_invocation_context(&recipe, &fixture_grant())
            .is_err());
    }

    #[test]
    fn digest_validator_rejects_uppercase_and_wrong_length() {
        assert!(is_lower_hex_digest(&"a".repeat(64)));
        assert!(!is_lower_hex_digest(&"A".repeat(64)));
        assert!(!is_lower_hex_digest(&"a".repeat(63)));
    }
}
