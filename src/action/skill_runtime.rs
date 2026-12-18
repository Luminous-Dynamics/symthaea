// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! Read-only, policy-aware execution for independently qualified skill recipes.
//!
//! This is the first SAS-TB runtime vertical slice. A skill recipe can request
//! only bounded file reads. It cannot encode shell commands, writes, network
//! access, instruments, arbitrary closures, or an unbounded plan.
//!
//! The host supplies (1) the current policy and sandbox at invocation time,
//! (2) a read-only capability grant, and (3) a qualification authority which
//! checks evidence authenticity and revocation. Each read is validated as
//! ActionIR, then opened relative to a pinned sandbox directory handle using
//! the platform's qualified no-follow resolver. No pathname-based fallback
//! is permitted for this skill runtime.
//!
//! Important boundary: this adapter accepts only a reference to the canonical
//! Verified Skill Artifact v1. Artifact signature/lifecycle verification and
//! capability-grant authorization are delegated to the host's
//! QualificationAuthority. Do not implement that authority using data supplied
//! by the skill candidate itself.

use super::{ActionIR, PolicyBundle, SandboxRoot};
use serde::{Deserialize, Serialize};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use thiserror::Error;
use uuid::Uuid;

/// Maximum number of read operations accepted in one recipe.
pub const MAX_SKILL_RECIPE_STEPS: usize = 32;

/// Maximum number of dependency pins in one recipe.
pub const MAX_SKILL_DEPENDENCIES: usize = 64;

/// Hard per-file byte ceiling for in-memory skill observations.
pub const MAX_SKILL_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Hard aggregate byte ceiling retained by one invocation.
pub const MAX_SKILL_TOTAL_OUTPUT_BYTES: u64 = 256 * 1024 * 1024;

/// Maximum number of distinct path prefixes in one host read grant.
pub const MAX_SKILL_READ_PREFIXES: usize = 64;

/// Versioned, declarative skill recipe.
///
/// Paths are relative to the sandbox root. Recipe fields are deliberately
/// plain data: no executable closures, command strings, or dynamic policy
/// requests can be embedded in a persisted skill.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkillRecipeV1 {
    pub schema_version: u32,
    pub skill_id: String,
    pub purpose: String,
    pub scope_id: String,
    pub dependencies: Vec<SkillDependencyPin>,
    pub steps: Vec<ReadOnlySkillStep>,
}

/// Exact dependency identity required by a recipe.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkillDependencyPin {
    pub name: String,
    /// Immutable version, content digest, or toolchain identity.
    pub digest: String,
}

/// The only operation supported by this initial skill runtime.
///
/// Unknown variants (including command execution and file mutation) fail
/// deserialization rather than being silently downgraded or ignored.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ReadOnlySkillStep {
    ReadFile { path: String },
}

impl SkillRecipeV1 {
    /// Validate the static, bounded recipe contract.
    pub fn validate(&self) -> Result<(), SkillAdmissionError> {
        if self.schema_version != 1 {
            return Err(SkillAdmissionError::InvalidRecipe(format!(
                "unsupported schema version {}",
                self.schema_version
            )));
        }
        if self.skill_id.trim().is_empty() || self.skill_id.len() > 128 {
            return Err(SkillAdmissionError::InvalidRecipe(
                "skill_id must be non-empty and at most 128 bytes".into(),
            ));
        }
        if self.purpose.trim().is_empty() || self.purpose.len() > 2048 {
            return Err(SkillAdmissionError::InvalidRecipe(
                "purpose must be non-empty and at most 2048 bytes".into(),
            ));
        }
        if self.scope_id.trim().is_empty() || self.scope_id.len() > 256 {
            return Err(SkillAdmissionError::InvalidRecipe(
                "scope_id must be non-empty and at most 256 bytes".into(),
            ));
        }
        if self.steps.is_empty() || self.steps.len() > MAX_SKILL_RECIPE_STEPS {
            return Err(SkillAdmissionError::InvalidRecipe(format!(
                "recipe must contain 1..={MAX_SKILL_RECIPE_STEPS} steps"
            )));
        }
        if self.dependencies.len() > MAX_SKILL_DEPENDENCIES {
            return Err(SkillAdmissionError::InvalidRecipe(format!(
                "recipe exceeds {MAX_SKILL_DEPENDENCIES} dependency pins"
            )));
        }

        let mut names = std::collections::BTreeSet::new();
        for dependency in &self.dependencies {
            if dependency.name.trim().is_empty()
                || dependency.digest.trim().is_empty()
                || dependency.name.len() > 256
                || dependency.digest.len() > 256
            {
                return Err(SkillAdmissionError::InvalidRecipe(
                    "dependency name and digest must be non-empty and bounded".into(),
                ));
            }
            if !names.insert(dependency.name.as_str()) {
                return Err(SkillAdmissionError::InvalidRecipe(format!(
                    "duplicate dependency pin: {}",
                    dependency.name
                )));
            }
        }

        for (index, step) in self.steps.iter().enumerate() {
            match step {
                ReadOnlySkillStep::ReadFile { path } if !is_safe_relative_path(path) => {
                    return Err(SkillAdmissionError::InvalidRecipe(format!(
                        "step {index} has an absolute, empty, or traversing path"
                    )));
                }
                ReadOnlySkillStep::ReadFile { .. } => {}
            }
        }

        Ok(())
    }

    /// Stable digest over the serialized recipe contract.
    ///
    /// The recipe contains ordered vectors and no unordered maps; field order
    /// is fixed by the struct definition. The digest is not a signature.
    pub fn recipe_digest(&self) -> Result<String, SkillAdmissionError> {
        let bytes = serde_json::to_vec(self)
            .map_err(|error| SkillAdmissionError::Serialization(error.to_string()))?;
        Ok(blake3::hash(&bytes).to_hex().to_string())
    }
}

/// Reference to the canonical Verified Skill Artifact v1 in the host registry.
///
/// The complete signed artifact remains owned by the existing discovery/skill
/// contract (#14525). This adapter deliberately stores only a registry key
/// and the artifact's SHA-256; it does not define a competing qualification
/// envelope or duplicate the canonical lifecycle schema.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkillQualificationReferenceV1 {
    pub artifact_id: String,
    pub artifact_sha256: String,
}

/// Verified claims projected by the host's canonical artifact verifier.
///
/// This is an adapter result, not a second persisted skill schema. The host
/// derives it from the canonical artifact after validating its JSON Schema,
/// issuer signature/key status, independent verification receipt, lifecycle,
/// source/dependency freshness, controls and held-out transfer evidence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedSkillClaimsV1 {
    pub artifact_sha256: String,
    /// BLAKE3 digest of the exact typed runtime recipe mapped from the
    /// canonical artifact's declared procedure.
    pub recipe_digest_blake3: String,
    pub test_harness_sha256: String,
    pub verifier_id: String,
    pub verification_receipt_sha256: String,
    pub qualification_policy_sha256: String,
    pub evaluator_identity: String,
}

/// Identity of the exact file object opened by the runtime.
///
/// The host input-snapshot verifier must compare this object identity, the
/// relative path and the observed content digest against an immutable,
/// host-owned manifest. Metadata alone is not an authenticity proof.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillOpenedFileIdentityV1 {
    pub size: u64,
    pub device: Option<u64>,
    pub inode: Option<u64>,
    pub link_count: Option<u64>,
    pub uid: Option<u32>,
    pub mode: Option<u32>,
    pub mtime_seconds: Option<i64>,
    pub mtime_nanoseconds: Option<i64>,
}

/// Host verification result binding an opened file and its bytes to one
/// immutable input-manifest entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkillInputSnapshotVerificationV1 {
    pub snapshot_manifest_sha256: String,
    pub manifest_entry_blake3: String,
    pub verification_receipt_blake3: String,
}

/// Host-owned authority for the canonical Verified Skill Artifact v1.
///
/// Implementations should resolve artifact_id from an allowlisted registry,
/// verify artifact_sha256 against its exact bytes, run the existing schema and
/// lifecycle validators, authenticate the issuer signature, ensure issuer /
/// evaluator / verifier separation, and enforce current freshness and revocation.
/// They must also bind the artifact's declared procedure to the exact typed
/// SkillRecipeV1 supplied here. The skill recipe itself must never supply this
/// implementation.
pub trait QualificationAuthority: Send + Sync {
    /// Resolve the current principal, scope, time, dependency environment and
    /// Phi observation from host-owned authenticated/runtime state. Do not
    /// trust values supplied by the skill candidate or agent request.
    fn resolve_invocation_context(
        &self,
        recipe: &SkillRecipeV1,
        grant: &ReadOnlySkillGrant,
    ) -> Result<SkillInvocationV1, String>;

    /// Return the current time from the host-owned clock. Qualification
    /// admission calls this method; no agent/caller timestamp is accepted.
    fn current_time_unix_ms(&self) -> Result<u64, String>;

    /// Verify the canonical artifact at the supplied host-resolved time.
    /// This method is called before every read step, not just once per run.
    fn verify(
        &self,
        recipe: &SkillRecipeV1,
        reference: &SkillQualificationReferenceV1,
        now_unix_ms: u64,
    ) -> Result<VerifiedSkillClaimsV1, String>;

    /// Verify that the bytes just read from this opened object are an exact
    /// entry in the immutable input snapshot named by the host-resolved context.
    /// The host must compare path, opened object identity and BLAKE3 content
    /// digest against its trusted snapshot manifest. A default implementation
    /// is intentionally absent: every authority must implement this check.
    fn verify_input_snapshot_entry(
        &self,
        recipe: &SkillRecipeV1,
        invocation: &SkillInvocationV1,
        relative_path: &str,
        opened_file: &SkillOpenedFileIdentityV1,
        content_digest_blake3: &str,
    ) -> Result<SkillInputSnapshotVerificationV1, String>;

    /// Verify that this exact capability grant was issued by the host ledger
    /// to the authenticated principal, is current and has not been revoked.
    /// Called before every read step. Return the SHA-256 digest of the
    /// immutable per-step authorization event/receipt.
    fn authorize_read_only_grant(
        &self,
        recipe: &SkillRecipeV1,
        reference: &SkillQualificationReferenceV1,
        grant: &ReadOnlySkillGrant,
        invocation: &SkillInvocationV1,
    ) -> Result<String, String>;
}

/// An admitted skill. Fields are private so callers cannot construct one by
/// merely deserializing a recipe or setting a "qualified" flag.
#[derive(Debug, Clone)]
pub struct QualifiedSkill {
    recipe: SkillRecipeV1,
    qualification_reference: SkillQualificationReferenceV1,
    verified_claims: VerifiedSkillClaimsV1,
}

impl QualifiedSkill {
    pub fn skill_id(&self) -> &str {
        &self.recipe.skill_id
    }

    pub fn recipe(&self) -> &SkillRecipeV1 {
        &self.recipe
    }

    pub fn qualification_reference(&self) -> &SkillQualificationReferenceV1 {
        &self.qualification_reference
    }

    pub fn verified_claims(&self) -> &VerifiedSkillClaimsV1 {
        &self.verified_claims
    }
}

/// Host-issued capability grant for the read-only skill runtime.
///
/// This grant intentionally has no write, shell, network, instrument, or
/// physical-action fields. A skill cannot widen it through recipe metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReadOnlySkillGrant {
    /// Registry identifier for the host-issued capability grant.
    pub grant_id: String,
    /// SHA-256 of the canonical grant record in the capability ledger.
    pub grant_sha256: String,
    pub scope_id: String,
    /// Relative path prefixes the host permits the skill to read.
    pub allowed_read_prefixes: Vec<String>,
    pub max_steps: usize,
    pub max_file_bytes: u64,
    pub max_total_output_bytes: u64,
    pub minimum_phi_milli: u16,
}

impl ReadOnlySkillGrant {
    pub fn validate(&self) -> Result<(), String> {
        if self.grant_id.trim().is_empty()
            || self.grant_id.len() > 256
            || !is_digest(&self.grant_sha256)
        {
            return Err("capability grant id or ledger SHA-256 is missing or invalid".into());
        }
        if self.scope_id.trim().is_empty() || self.scope_id.len() > 256 {
            return Err("capability grant scope must be non-empty and at most 256 bytes".into());
        }
        if self.allowed_read_prefixes.is_empty()
            || self.allowed_read_prefixes.len() > MAX_SKILL_READ_PREFIXES
        {
            return Err(format!(
                "capability grant must contain 1..={MAX_SKILL_READ_PREFIXES} read prefixes"
            ));
        }
        if self.max_steps == 0 || self.max_steps > MAX_SKILL_RECIPE_STEPS {
            return Err("capability grant max_steps is outside the supported range".into());
        }
        if self.max_file_bytes == 0
            || self.max_file_bytes > MAX_SKILL_FILE_BYTES
            || self.max_total_output_bytes == 0
            || self.max_total_output_bytes > MAX_SKILL_TOTAL_OUTPUT_BYTES
        {
            return Err(format!(
                "capability grant output limits must be within 1..={MAX_SKILL_FILE_BYTES} bytes per file and 1..={MAX_SKILL_TOTAL_OUTPUT_BYTES} bytes per invocation"
            ));
        }
        if self.minimum_phi_milli > 1000 {
            return Err("minimum_phi_milli must be in 0..=1000".into());
        }
        let mut unique_prefixes = std::collections::BTreeSet::new();
        for prefix in &self.allowed_read_prefixes {
            if !is_safe_relative_path(prefix) {
                return Err(format!("invalid read prefix: {prefix}"));
            }
            if !unique_prefixes.insert(prefix.as_str()) {
                return Err(format!("duplicate read prefix: {prefix}"));
            }
        }
        Ok(())
    }

    fn allows_path(&self, relative_path: &str) -> bool {
        let path = Path::new(relative_path);
        self.allowed_read_prefixes
            .iter()
            .any(|prefix| path.starts_with(Path::new(prefix)))
    }
}

/// Host-resolved invocation facts. These must be supplied by the trusted
/// QualificationAuthority, never copied from an agent request. Environment
/// pins are compared exactly with the recipe before each read.
#[derive(Debug, Clone)]
pub struct SkillInvocationV1 {
    /// Authenticated principal initiating this invocation.
    pub principal_id: String,
    pub scope_id: String,
    pub current_dependencies: Vec<SkillDependencyPin>,
    /// SHA-256 of the host-attested runtime/toolchain/dependency environment manifest.
    pub environment_manifest_sha256: String,
    /// SHA-256 of the immutable input snapshot manifest approved for this run.
    pub input_snapshot_manifest_sha256: String,
    pub now_unix_ms: u64,
    pub current_phi: f64,
}

/// Status of a full skill invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkillRunStatus {
    Completed,
    Rejected,
    Failed,
}

/// Status of an individual skill step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkillStepStatus {
    Completed,
    Rejected,
    Failed,
}

/// Evidence record for one read step. Actual file bytes are returned
/// separately; the receipt stores only a digest and byte count.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillStepReceiptV1 {
    pub step_index: usize,
    pub operation: String,
    pub relative_path: String,
    pub action_digest: Option<String>,
    pub output_digest: Option<String>,
    pub output_bytes: u64,
    pub file_size_at_open: Option<u64>,
    pub file_device: Option<u64>,
    pub file_inode: Option<u64>,
    pub file_link_count: Option<u64>,
    pub file_uid: Option<u32>,
    pub file_mode: Option<u32>,
    pub file_mtime_seconds: Option<i64>,
    pub file_mtime_nanoseconds: Option<i64>,
    pub principal_id: Option<String>,
    pub authorized_at_unix_ms: Option<u64>,
    pub authorization_receipt_sha256: Option<String>,
    pub input_snapshot_entry_blake3: Option<String>,
    pub input_snapshot_verification_receipt_blake3: Option<String>,
    pub status: SkillStepStatus,
    pub error: Option<String>,
}

/// Immutable-at-return run record. The host should persist and sign this
/// receipt before it is treated as independent evidence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillRunReceiptV1 {
    pub schema_version: u32,
    pub run_id: String,
    pub skill_id: String,
    pub recipe_digest: String,
    pub qualification_artifact_sha256: String,
    pub harness_digest: String,
    pub verifier_id: String,
    pub verification_receipt_sha256: String,
    pub qualification_policy_sha256: String,
    pub evaluator_identity: String,
    pub capability_grant_id: String,
    pub capability_grant_sha256: String,
    pub capability_authorization_receipts_root_blake3: Option<String>,
    pub principal_id: String,
    pub scope_id: String,
    pub invoked_at_unix_ms: u64,
    pub dependency_digest: String,
    pub environment_manifest_sha256: String,
    pub input_snapshot_manifest_sha256: String,
    pub input_snapshot_verifications_root_blake3: Option<String>,
    pub policy_digest: String,
    pub sandbox_root_digest: String,
    pub execution_mode: String,
    pub status: SkillRunStatus,
    pub steps: Vec<SkillStepReceiptV1>,
    pub error: Option<String>,
}

impl SkillRunReceiptV1 {
    /// Content digest suitable for a host receipt ledger.
    pub fn receipt_digest(&self) -> Result<String, String> {
        let bytes = serde_json::to_vec(self).map_err(|error| error.to_string())?;
        Ok(blake3::hash(&bytes).to_hex().to_string())
    }
}

/// In-memory read result returned to the caller; large outputs are bounded
/// before they enter this structure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillStepOutputV1 {
    pub step_index: usize,
    pub relative_path: String,
    pub bytes: Vec<u8>,
}

/// Receipt plus bounded observations from the invocation.
#[derive(Debug, Clone)]
pub struct SkillExecutionResultV1 {
    pub receipt: SkillRunReceiptV1,
    pub outputs: Vec<SkillStepOutputV1>,
}

/// Qualification admission errors.
#[derive(Debug, Error)]
pub enum SkillAdmissionError {
    #[error("invalid skill recipe: {0}")]
    InvalidRecipe(String),
    #[error("invalid canonical skill artifact reference or verified claims: {0}")]
    InvalidQualification(String),
    #[error("qualification artifact digest mismatch: expected {expected}, verifier returned {actual}")]
    DigestMismatch { expected: String, actual: String },
    #[error("canonical artifact recipe binding mismatch: expected {expected}, verifier returned {actual}")]
    RecipeBindingMismatch { expected: String, actual: String },
    #[error("qualification authority rejected skill: {0}")]
    AuthorityRejected(String),
    #[error("serialization failed: {0}")]
    Serialization(String),
}

/// Read-only adapter over the existing policy-checked ActionIR executor.
pub struct ReadOnlySkillRuntime {
    qualification_authority: std::sync::Arc<dyn QualificationAuthority>,
}

impl ReadOnlySkillRuntime {
    pub fn new(
        qualification_authority: std::sync::Arc<dyn QualificationAuthority>,
    ) -> Self {
        Self {
            qualification_authority,
        }
    }

    /// Admit a recipe against the existing canonical Verified Skill Artifact v1.
    ///
    /// The host authority verifies the complete artifact and binds its declared
    /// procedure to the exact recipe digest; this adapter does not reinterpret
    /// or duplicate the canonical artifact schema.
    pub fn qualify(
        &self,
        recipe: SkillRecipeV1,
        qualification_reference: SkillQualificationReferenceV1,
    ) -> Result<QualifiedSkill, SkillAdmissionError> {
        recipe.validate()?;
        validate_qualification_reference(&qualification_reference)?;

        let now_unix_ms = self
            .qualification_authority
            .current_time_unix_ms()
            .map_err(SkillAdmissionError::AuthorityRejected)?;
        let verified_claims = self
            .qualification_authority
            .verify(&recipe, &qualification_reference, now_unix_ms)
            .map_err(SkillAdmissionError::AuthorityRejected)?;
        validate_verified_claims(&recipe, &qualification_reference, &verified_claims)?;

        Ok(QualifiedSkill {
            recipe,
            qualification_reference,
            verified_claims,
        })
    }

    /// Invoke a qualified skill under the current policy, sandbox and
    /// host-issued read-only grant. Every attempt yields a receipt, including
    /// rejected and failed invocations.
    pub fn invoke(
        &self,
        skill: &QualifiedSkill,
        grant: &ReadOnlySkillGrant,
        current_policy: &PolicyBundle,
        sandbox: &SandboxRoot,
    ) -> SkillExecutionResultV1 {
        let (invocation, invocation_error) = match self
            .qualification_authority
            .resolve_invocation_context(&skill.recipe, grant)
        {
            Ok(invocation) => (invocation, None),
            Err(error) => (
                SkillInvocationV1 {
                    principal_id: String::new(),
                    scope_id: String::new(),
                    current_dependencies: Vec::new(),
                    environment_manifest_sha256: String::new(),
                    input_snapshot_manifest_sha256: String::new(),
                    now_unix_ms: 0,
                    current_phi: 0.0,
                },
                Some(error),
            ),
        };
        let mut read_only_policy = current_policy.clone();
        read_only_policy.capabilities.filesystem.write_patterns.clear();
        read_only_policy.capabilities.shell.allowed_programs.clear();
        read_only_policy.capabilities.network.enabled = false;
        read_only_policy.capabilities.network.allowed_hosts.clear();
        read_only_policy.capabilities.network.allowed_ports.clear();

        // Evidence-critical digests must never silently become empty strings.
        // Keep explicit errors in the rejected receipt and do not execute when
        // recipe, dependency or policy serialization cannot be committed.
        let recipe_digest_result = skill.recipe.recipe_digest();
        let dependency_digest_result = digest_json(&invocation.current_dependencies);
        let policy_digest_result = digest_json(&read_only_policy);
        let mut digest_errors = Vec::new();

        let recipe_digest = match recipe_digest_result {
            Ok(digest) => digest,
            Err(error) => {
                digest_errors.push(format!("recipe digest failed: {error}"));
                String::new()
            }
        };
        let dependency_digest = match dependency_digest_result {
            Ok(digest) => digest,
            Err(error) => {
                digest_errors.push(format!("dependency digest failed: {error}"));
                String::new()
            }
        };
        let policy_digest = match policy_digest_result {
            Ok(digest) => digest,
            Err(error) => {
                digest_errors.push(format!("policy digest failed: {error}"));
                String::new()
            }
        };
        let digest_error = if digest_errors.is_empty() {
            None
        } else {
            Some(digest_errors.join("; "))
        };

        let mut result = SkillExecutionResultV1 {
            receipt: SkillRunReceiptV1 {
                schema_version: 1,
                run_id: Uuid::new_v4().to_string(),
                skill_id: skill.recipe.skill_id.clone(),
                recipe_digest: recipe_digest.clone(),
                qualification_artifact_sha256: skill.qualification_reference.artifact_sha256.clone(),
                harness_digest: skill.verified_claims.test_harness_sha256.clone(),
                verifier_id: skill.verified_claims.verifier_id.clone(),
                verification_receipt_sha256: skill.verified_claims.verification_receipt_sha256.clone(),
                qualification_policy_sha256: skill.verified_claims.qualification_policy_sha256.clone(),
                evaluator_identity: skill.verified_claims.evaluator_identity.clone(),
                capability_grant_id: grant.grant_id.clone(),
                capability_grant_sha256: grant.grant_sha256.clone(),
                capability_authorization_receipts_root_blake3: None,
                principal_id: invocation.principal_id.clone(),
                scope_id: invocation.scope_id.clone(),
                invoked_at_unix_ms: invocation.now_unix_ms,
                dependency_digest,
                environment_manifest_sha256: invocation.environment_manifest_sha256.clone(),
                input_snapshot_manifest_sha256: invocation.input_snapshot_manifest_sha256.clone(),
                input_snapshot_verifications_root_blake3: None,
                policy_digest: policy_digest.clone(),
                sandbox_root_digest: blake3::hash(
                    sandbox.root().to_string_lossy().as_bytes(),
                )
                .to_hex()
                .to_string(),
                execution_mode: "read_only_observed".into(),
                status: SkillRunStatus::Rejected,
                steps: Vec::new(),
                error: None,
            },
            outputs: Vec::new(),
        };

        let reject = |result: &mut SkillExecutionResultV1, message: String| {
            result.receipt.status = SkillRunStatus::Rejected;
            result.receipt.error = Some(message);
        };

        if let Some(error) = invocation_error {
            reject(
                &mut result,
                format!("host invocation context unavailable: {error}"),
            );
            return result;
        }
        if let Some(error) = digest_error {
            reject(&mut result, error);
            return result;
        }
        if !is_digest(&invocation.environment_manifest_sha256) {
            reject(
                &mut result,
                "host environment manifest digest is missing or invalid".into(),
            );
            return result;
        }
        if !is_digest(&invocation.input_snapshot_manifest_sha256) {
            reject(
                &mut result,
                "host input snapshot manifest digest is missing or invalid".into(),
            );
            return result;
        }
        if invocation.principal_id.trim().is_empty() || invocation.principal_id.len() > 256 {
            reject(
                &mut result,
                "host-resolved principal ID must be non-empty and at most 256 bytes".into(),
            );
            return result;
        }
        if invocation.scope_id.trim().is_empty() || invocation.scope_id.len() > 256 {
            reject(
                &mut result,
                "host-resolved scope ID must be non-empty and at most 256 bytes".into(),
            );
            return result;
        }
        if invocation.current_dependencies.len() > MAX_SKILL_DEPENDENCIES {
            reject(
                &mut result,
                "host-resolved dependency manifest exceeds the supported pin count".into(),
            );
            return result;
        }
        if let Err(error) = skill.recipe.validate() {
            reject(&mut result, error.to_string());
            return result;
        }
        if skill.recipe.steps.len() > grant.max_steps {
            reject(&mut result, "recipe exceeds the host grant step budget".into());
            return result;
        }
        if let Err(error) = grant.validate() {
            reject(&mut result, error);
            return result;
        }
        if invocation.scope_id != skill.recipe.scope_id
            || invocation.scope_id != grant.scope_id
        {
            reject(&mut result, "invocation, recipe and grant scopes do not match".into());
            return result;
        }
        if !same_dependency_pins(
            &skill.recipe.dependencies,
            &invocation.current_dependencies,
        ) {
            reject(
                &mut result,
                "current dependencies do not match the recipe pins".into(),
            );
            return result;
        }
        if !invocation.current_phi.is_finite()
            || !(0.0..=1.0).contains(&invocation.current_phi)
            || invocation.current_phi * 1000.0 < grant.minimum_phi_milli as f64
        {
            reject(&mut result, "current Phi is invalid or below the host grant".into());
            return result;
        }
        // The policy digest was captured before admission checks so rejected
        // invocations retain the exact policy context that evaluated them.
        let mut total_output_bytes = 0_u64;
        let mut authorization_root: Option<String> = None;
        let mut input_snapshot_verification_root: Option<String> = None;
        for (step_index, step) in skill.recipe.steps.iter().enumerate() {
            let ReadOnlySkillStep::ReadFile { path } = step;
            let relative_path = PathBuf::from(path);

            // Validate the requested relative ActionIR against the active policy.
            // Actual opening is performed through the pinned sandbox directory
            // handle; the generic executor's pathname read is not used here.
            let action = ActionIR::ReadFile {
                path: relative_path.clone(),
                encoding: None,
            };
            let action_digest = match digest_json(&action) {
                Ok(digest) => digest,
                Err(error) => {
                    let message = format!("action digest serialization failed: {error}");
                    result.receipt.steps.push(failed_step(
                        step_index,
                        "read_file",
                        path,
                        &action,
                        message.clone(),
                    ));
                    result.receipt.status = SkillRunStatus::Failed;
                    result.receipt.error = Some(message);
                    return result;
                }
            };

            // Resolve fresh authenticated host facts and re-check the artifact
            // and grant before every read. Revocation after one step therefore
            // blocks a subsequent step in the same run.
            let step_invocation = match self
                .qualification_authority
                .resolve_invocation_context(&skill.recipe, grant)
            {
                Ok(context) => context,
                Err(error) => {
                    result.receipt.steps.push(rejected_step(
                        step_index,
                        "read_file",
                        path,
                        &action,
                        format!("host invocation context unavailable: {error}"),
                    ));
                    result.receipt.status = SkillRunStatus::Rejected;
                    result.receipt.error = Some("host invocation context unavailable".into());
                    return result;
                }
            };

            if !is_digest(&step_invocation.environment_manifest_sha256)
                || step_invocation.environment_manifest_sha256 != invocation.environment_manifest_sha256
            {
                result.receipt.steps.push(rejected_step(
                    step_index,
                    "read_file",
                    path,
                    &action,
                    "attested environment manifest changed or became invalid during invocation".into(),
                ));
                result.receipt.status = SkillRunStatus::Rejected;
                result.receipt.error = Some("attested environment manifest changed during invocation".into());
                return result;
            }
            if !is_digest(&step_invocation.input_snapshot_manifest_sha256)
                || step_invocation.input_snapshot_manifest_sha256
                    != invocation.input_snapshot_manifest_sha256
            {
                result.receipt.steps.push(rejected_step(
                    step_index,
                    "read_file",
                    path,
                    &action,
                    "immutable input snapshot manifest changed during invocation".into(),
                ));
                result.receipt.status = SkillRunStatus::Rejected;
                result.receipt.error = Some("immutable input snapshot manifest changed during invocation".into());
                return result;
            }
            if step_invocation.principal_id.trim().is_empty()
                || step_invocation.principal_id.len() > 256
                || step_invocation.principal_id != invocation.principal_id
            {
                result.receipt.steps.push(rejected_step(
                    step_index,
                    "read_file",
                    path,
                    &action,
                    "authenticated principal changed during invocation".into(),
                ));
                result.receipt.status = SkillRunStatus::Rejected;
                result.receipt.error = Some("authenticated principal changed during invocation".into());
                return result;
            }
            if step_invocation.scope_id.trim().is_empty()
                || step_invocation.scope_id.len() > 256
                || step_invocation.scope_id != skill.recipe.scope_id
                || step_invocation.scope_id != grant.scope_id
            {
                result.receipt.steps.push(rejected_step(
                    step_index,
                    "read_file",
                    path,
                    &action,
                    "invocation, recipe and grant scopes do not match".into(),
                ));
                result.receipt.status = SkillRunStatus::Rejected;
                result.receipt.error = Some("invocation, recipe and grant scopes do not match".into());
                return result;
            }
            if !same_dependency_pins(
                &skill.recipe.dependencies,
                &step_invocation.current_dependencies,
            ) {
                result.receipt.steps.push(rejected_step(
                    step_index,
                    "read_file",
                    path,
                    &action,
                    "current dependencies do not match recipe pins".into(),
                ));
                result.receipt.status = SkillRunStatus::Rejected;
                result.receipt.error = Some("current dependencies do not match recipe pins".into());
                return result;
            }
            if !step_invocation.current_phi.is_finite()
                || !(0.0..=1.0).contains(&step_invocation.current_phi)
                || step_invocation.current_phi * 1000.0 < grant.minimum_phi_milli as f64
            {
                result.receipt.steps.push(rejected_step(
                    step_index,
                    "read_file",
                    path,
                    &action,
                    "current Phi is invalid or below the host grant".into(),
                ));
                result.receipt.status = SkillRunStatus::Rejected;
                result.receipt.error = Some("current Phi is invalid or below the host grant".into());
                return result;
            }

            match self.qualification_authority.verify(
                &skill.recipe,
                &skill.qualification_reference,
                step_invocation.now_unix_ms,
            ) {
                Ok(current_claims) if current_claims == skill.verified_claims => {}
                Ok(_) => {
                    result.receipt.steps.push(rejected_step(
                        step_index,
                        "read_file",
                        path,
                        &action,
                        "canonical skill artifact claims changed after admission".into(),
                    ));
                    result.receipt.status = SkillRunStatus::Rejected;
                    result.receipt.error = Some("canonical skill artifact claims changed".into());
                    return result;
                }
                Err(error) => {
                    result.receipt.steps.push(rejected_step(
                        step_index,
                        "read_file",
                        path,
                        &action,
                        format!("canonical skill artifact is stale, revoked or invalid: {error}"),
                    ));
                    result.receipt.status = SkillRunStatus::Rejected;
                    result.receipt.error = Some("canonical skill artifact is stale, revoked or invalid".into());
                    return result;
                }
            }

            if !grant.allows_path(path) {
                result.receipt.steps.push(rejected_step(
                    step_index,
                    "read_file",
                    path,
                    &action,
                    format!("path is outside the host read grant: {path}"),
                ));
                result.receipt.status = SkillRunStatus::Rejected;
                result.receipt.error = Some("path is outside the host read grant".into());
                return result;
            }

            if let Err(error) = action.validate(
                &read_only_policy,
                sandbox,
                step_invocation.current_phi,
            ) {
                result.receipt.steps.push(rejected_step(
                    step_index,
                    "read_file",
                    path,
                    &action,
                    format!("{error:?}"),
                ));
                result.receipt.status = SkillRunStatus::Rejected;
                result.receipt.error = Some("read step rejected by active policy".into());
                return result;
            }

            // This is the last host authorization check before the OS-level
            // open. It is repeated for every step and bound to this principal.
            let authorization_receipt_sha256 = match self
                .qualification_authority
                .authorize_read_only_grant(
                    &skill.recipe,
                    &skill.qualification_reference,
                    grant,
                    &step_invocation,
                )
            {
                Ok(digest) if is_digest(&digest) => digest,
                Ok(_) => {
                    result.receipt.steps.push(rejected_step(
                        step_index,
                        "read_file",
                        path,
                        &action,
                        "capability authority returned an invalid receipt digest".into(),
                    ));
                    result.receipt.status = SkillRunStatus::Rejected;
                    result.receipt.error = Some("invalid capability authorization receipt".into());
                    return result;
                }
                Err(error) => {
                    result.receipt.steps.push(rejected_step(
                        step_index,
                        "read_file",
                        path,
                        &action,
                        format!("host capability grant rejected: {error}"),
                    ));
                    result.receipt.status = SkillRunStatus::Rejected;
                    result.receipt.error = Some("host capability grant rejected".into());
                    return result;
                }
            };

            authorization_root = Some(extend_authorization_root(
                authorization_root.as_deref(),
                &authorization_receipt_sha256,
            ));
            result.receipt.capability_authorization_receipts_root_blake3 =
                authorization_root.clone();

            let remaining_bytes = grant
                .max_total_output_bytes
                .saturating_sub(total_output_bytes);
            let step_byte_limit = grant.max_file_bytes.min(remaining_bytes);
            let mut opened = match sandbox.open_skill_read(&relative_path) {
                Ok(file) => file,
                Err(error) => {
                    let message = error.to_string();
                    let rejected = is_read_policy_rejection(&error);
                    let mut step_receipt = if rejected {
                        rejected_step(step_index, "read_file", path, &action, message.clone())
                    } else {
                        failed_step(step_index, "read_file", path, &action, message.clone())
                    };
                    attach_authorization_receipt(
                        &mut step_receipt,
                        &step_invocation,
                        &authorization_receipt_sha256,
                    );
                    result.receipt.steps.push(step_receipt);
                    result.receipt.status = if rejected {
                        SkillRunStatus::Rejected
                    } else {
                        SkillRunStatus::Failed
                    };
                    result.receipt.error = Some(message);
                    return result;
                }
            };

            let file_identity = match opened_file_identity(&opened) {
                Ok(identity) => identity,
                Err(error) => {
                    let message = format!("opened file identity unavailable: {error}");
                    let mut step_receipt =
                        failed_step(step_index, "read_file", path, &action, message.clone());
                    attach_authorization_receipt(
                        &mut step_receipt,
                        &step_invocation,
                        &authorization_receipt_sha256,
                    );
                    result.receipt.steps.push(step_receipt);
                    result.receipt.status = SkillRunStatus::Failed;
                    result.receipt.error = Some(message);
                    return result;
                }
            };

            // A skill input must be a uniquely-linked file. This blocks
            // same-filesystem hard-link aliases that would otherwise expose
            // an inode whose other names may lie outside the sandbox.
            if matches!(file_identity.link_count, Some(link_count) if link_count != 1) {
                let message = "skill input has a hard-link count other than one".to_string();
                let mut step_receipt =
                    rejected_step(step_index, "read_file", path, &action, message.clone());
                attach_authorization_receipt(
                    &mut step_receipt,
                    &step_invocation,
                    &authorization_receipt_sha256,
                );
                attach_file_identity(&mut step_receipt, &file_identity);
                result.receipt.steps.push(step_receipt);
                result.receipt.status = SkillRunStatus::Rejected;
                result.receipt.error = Some(message);
                return result;
            }

            let bytes = match read_file_bounded(&mut opened, step_byte_limit) {
                Ok(bytes) => bytes,
                Err(error) => {
                    let message = error.to_string();
                    let rejected = is_read_policy_rejection(&error);
                    let mut step_receipt = if rejected {
                        rejected_step(step_index, "read_file", path, &action, message.clone())
                    } else {
                        failed_step(step_index, "read_file", path, &action, message.clone())
                    };
                    attach_authorization_receipt(
                        &mut step_receipt,
                        &step_invocation,
                        &authorization_receipt_sha256,
                    );
                    attach_file_identity(&mut step_receipt, &file_identity);
                    result.receipt.steps.push(step_receipt);
                    result.receipt.status = if rejected {
                        SkillRunStatus::Rejected
                    } else {
                        SkillRunStatus::Failed
                    };
                    result.receipt.error = Some(message);
                    return result;
                }
            };

            let after_identity = match opened_file_identity(&opened) {
                Ok(identity) => identity,
                Err(error) => {
                    let message = format!("opened file identity could not be rechecked: {error}");
                    let mut step_receipt =
                        failed_step(step_index, "read_file", path, &action, message.clone());
                    attach_authorization_receipt(
                        &mut step_receipt,
                        &step_invocation,
                        &authorization_receipt_sha256,
                    );
                    attach_file_identity(&mut step_receipt, &file_identity);
                    result.receipt.steps.push(step_receipt);
                    result.receipt.status = SkillRunStatus::Failed;
                    result.receipt.error = Some(message);
                    return result;
                }
            };
            if after_identity != file_identity {
                let message = "opened file metadata changed during the read".to_string();
                let mut step_receipt =
                    rejected_step(step_index, "read_file", path, &action, message.clone());
                attach_authorization_receipt(
                    &mut step_receipt,
                    &step_invocation,
                    &authorization_receipt_sha256,
                );
                attach_file_identity(&mut step_receipt, &file_identity);
                result.receipt.steps.push(step_receipt);
                result.receipt.status = SkillRunStatus::Rejected;
                result.receipt.error = Some(message);
                return result;
            }

            let output_digest = blake3::hash(&bytes).to_hex().to_string();
            let snapshot_verification = match self
                .qualification_authority
                .verify_input_snapshot_entry(
                    &skill.recipe,
                    &step_invocation,
                    path,
                    &file_identity,
                    &output_digest,
                )
            {
                Ok(verification)
                    if verification.snapshot_manifest_sha256
                        == invocation.input_snapshot_manifest_sha256
                        && is_digest(&verification.manifest_entry_blake3)
                        && is_digest(&verification.verification_receipt_blake3) =>
                {
                    verification
                }
                Ok(_) => {
                    let message = "host input-snapshot verification did not bind the declared manifest or returned invalid digests".to_string();
                    let mut step_receipt =
                        rejected_step(step_index, "read_file", path, &action, message.clone());
                    attach_authorization_receipt(
                        &mut step_receipt,
                        &step_invocation,
                        &authorization_receipt_sha256,
                    );
                    attach_file_identity(&mut step_receipt, &file_identity);
                    result.receipt.steps.push(step_receipt);
                    result.receipt.status = SkillRunStatus::Rejected;
                    result.receipt.error = Some(message);
                    return result;
                }
                Err(error) => {
                    let message = format!("host input-snapshot verification rejected the opened object: {error}");
                    let mut step_receipt =
                        rejected_step(step_index, "read_file", path, &action, message.clone());
                    attach_authorization_receipt(
                        &mut step_receipt,
                        &step_invocation,
                        &authorization_receipt_sha256,
                    );
                    attach_file_identity(&mut step_receipt, &file_identity);
                    result.receipt.steps.push(step_receipt);
                    result.receipt.status = SkillRunStatus::Rejected;
                    result.receipt.error = Some(message);
                    return result;
                }
            };

            input_snapshot_verification_root = Some(extend_input_snapshot_root(
                input_snapshot_verification_root.as_deref(),
                &verification_receipt_blake3(&snapshot_verification),
            ));
            result.receipt.input_snapshot_verifications_root_blake3 =
                input_snapshot_verification_root.clone();

            total_output_bytes += bytes.len() as u64;
            result.receipt.steps.push(SkillStepReceiptV1 {
                step_index,
                operation: "read_file".into(),
                relative_path: path.clone(),
                action_digest: Some(action_digest),
                output_digest: Some(output_digest),
                output_bytes: bytes.len() as u64,
                file_size_at_open: Some(file_identity.size),
                file_device: file_identity.device,
                file_inode: file_identity.inode,
                file_link_count: file_identity.link_count,
                file_uid: file_identity.uid,
                file_mode: file_identity.mode,
                file_mtime_seconds: file_identity.mtime_seconds,
                file_mtime_nanoseconds: file_identity.mtime_nanoseconds,
                principal_id: Some(step_invocation.principal_id.clone()),
                authorized_at_unix_ms: Some(step_invocation.now_unix_ms),
                authorization_receipt_sha256: Some(authorization_receipt_sha256),
                input_snapshot_entry_blake3: Some(snapshot_verification.manifest_entry_blake3),
                input_snapshot_verification_receipt_blake3: Some(
                    snapshot_verification.verification_receipt_blake3,
                ),
                status: SkillStepStatus::Completed,
                error: None,
            });
            result.outputs.push(SkillStepOutputV1 {
                step_index,
                relative_path: path.clone(),
                bytes,
            });
        }

        result.receipt.status = SkillRunStatus::Completed;
        result
    }
}

fn validate_qualification_reference(
    reference: &SkillQualificationReferenceV1,
) -> Result<(), SkillAdmissionError> {
    if reference.artifact_id.trim().is_empty()
        || reference.artifact_id.len() > 256
        || !is_digest(&reference.artifact_sha256)
    {
        return Err(SkillAdmissionError::InvalidQualification(
            "artifact registry id or SHA-256 digest is missing or invalid".into(),
        ));
    }
    Ok(())
}

fn validate_verified_claims(
    recipe: &SkillRecipeV1,
    reference: &SkillQualificationReferenceV1,
    claims: &VerifiedSkillClaimsV1,
) -> Result<(), SkillAdmissionError> {
    if claims.artifact_sha256 != reference.artifact_sha256 {
        return Err(SkillAdmissionError::DigestMismatch {
            expected: reference.artifact_sha256.clone(),
            actual: claims.artifact_sha256.clone(),
        });
    }
    let expected_recipe_digest = recipe.recipe_digest()?;
    if claims.recipe_digest_blake3 != expected_recipe_digest {
        return Err(SkillAdmissionError::RecipeBindingMismatch {
            expected: expected_recipe_digest,
            actual: claims.recipe_digest_blake3.clone(),
        });
    }
    if !is_digest(&claims.test_harness_sha256)
        || !is_digest(&claims.verification_receipt_sha256)
        || !is_digest(&claims.qualification_policy_sha256)
        || claims.verifier_id.trim().is_empty()
        || claims.evaluator_identity.trim().is_empty()
    {
        return Err(SkillAdmissionError::InvalidQualification(
            "canonical artifact verifier returned incomplete or invalid verified claims".into(),
        ));
    }
    Ok(())
}
/// Classify path-resolution and configured-budget errors as policy rejection.
///
/// Linux exposes some resolver denials (notably ELOOP and EXDEV) through raw
/// errno rather than a stable std::io::ErrorKind. Keep those mappings local
/// to the Linux implementation instead of depending on nightly ErrorKind APIs.
fn is_read_policy_rejection(error: &std::io::Error) -> bool {
    if matches!(
        error.kind(),
        std::io::ErrorKind::PermissionDenied
            | std::io::ErrorKind::InvalidInput
            | std::io::ErrorKind::InvalidData
            | std::io::ErrorKind::Unsupported
            | std::io::ErrorKind::CrossesDevices
            | std::io::ErrorKind::WouldBlock
    ) {
        return true;
    }

    #[cfg(target_os = "linux")]
    if let Some(code) = error.raw_os_error() {
        return code == libc::ELOOP
            || code == libc::EXDEV
            || code == libc::EAGAIN
            || code == libc::ENOSYS
            || code == libc::EACCES
            || code == libc::EPERM;
    }

    false
}

/// Read no more than max_bytes + 1 bytes from an already-open regular file.
///
/// The extra byte distinguishes an exactly-at-limit file from an oversized
/// or concurrently growing file. The read itself, rather than a prior
/// metadata check, enforces the ceiling.
fn read_file_bounded(
    file: &mut std::fs::File,
    max_bytes: u64,
) -> std::io::Result<Vec<u8>> {
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "skill read target is not a regular file",
        ));
    }
    if metadata.len() > max_bytes {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "file exceeds the active skill read budget",
        ));
    }
    read_stream_bounded(file, max_bytes)
}

/// Enforce the byte ceiling on the stream itself, independently of file size
/// metadata. This is testable with streams that continue producing bytes.
fn read_stream_bounded<R: Read>(
    mut reader: R,
    max_bytes: u64,
) -> std::io::Result<Vec<u8>> {
    const READ_CHUNK_BYTES: usize = 8 * 1024;

    let read_limit = max_bytes.checked_add(1).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "skill read budget overflow",
        )
    })?;
    let read_limit = usize::try_from(read_limit).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "skill read budget does not fit in address space",
        )
    })?;

    let mut bytes = Vec::new();
    let mut buffer = [0_u8; READ_CHUNK_BYTES];

    loop {
        let remaining = read_limit.saturating_sub(bytes.len());
        if remaining == 0 {
            break;
        }
        let requested = remaining.min(buffer.len());

        let count = match reader.read(&mut buffer[..requested]) {
            Ok(0) => break,
            Ok(count) => count,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        };

        // Reserve only for bytes actually received. The reader is never asked
        // for more than the remaining budget plus the one-byte overflow marker.
        bytes.try_reserve_exact(count).map_err(|error| {
            std::io::Error::new(
                std::io::ErrorKind::Other,
                format!("could not reserve bounded skill read buffer: {error}"),
            )
        })?;
        bytes.extend_from_slice(&buffer[..count]);

        if bytes.len() as u64 > max_bytes {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "stream exceeded the active skill read budget",
            ));
        }
    }

    Ok(bytes)
}

fn is_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn is_safe_relative_path(value: &str) -> bool {
    if value.trim().is_empty() {
        return false;
    }
    let path = Path::new(value);
    if path.is_absolute() {
        return false;
    }
    let mut saw_component = false;
    if value.len() > 1024 {
        return false;
    }
    for component in path.components() {
        match component {
            Component::Normal(_) => saw_component = true,
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return false,
        }
    }
    saw_component
}

fn same_dependency_pins(
    expected: &[SkillDependencyPin],
    actual: &[SkillDependencyPin],
) -> bool {
    // Recipe pins are bounded to MAX_SKILL_DEPENDENCIES; reject oversized host
    // contexts before cloning or sorting an untrusted/buggy vector.
    if expected.len() != actual.len() || actual.len() > MAX_SKILL_DEPENDENCIES {
        return false;
    }
    let mut expected = expected.to_vec();
    let mut actual = actual.to_vec();
    expected.sort();
    actual.sort();
    expected == actual
}

fn verification_receipt_blake3(verification: &SkillInputSnapshotVerificationV1) -> String {
    verification.verification_receipt_blake3.clone()
}

fn extend_input_snapshot_root(previous: Option<&str>, next_sha256: &str) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"luminous:skill-input-snapshot-verification-chain:v1\0");
    if let Some(previous) = previous {
        hasher.update(previous.as_bytes());
    }
    hasher.update(next_sha256.as_bytes());
    hasher.finalize().to_hex().to_string()
}

fn extend_authorization_root(previous: Option<&str>, next_sha256: &str) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"luminous:skill-capability-authorization-chain:v1\0");
    if let Some(previous) = previous {
        hasher.update(previous.as_bytes());
    }
    hasher.update(next_sha256.as_bytes());
    hasher.finalize().to_hex().to_string()
}

fn digest_json<T: Serialize>(value: &T) -> Result<String, String> {
    let bytes = serde_json::to_vec(value).map_err(|error| error.to_string())?;
    Ok(blake3::hash(&bytes).to_hex().to_string())
}

fn rejected_step(
    index: usize,
    operation: &str,
    path: &str,
    action: &ActionIR,
    error: String,
) -> SkillStepReceiptV1 {
    SkillStepReceiptV1 {
        step_index: index,
        operation: operation.into(),
        relative_path: path.into(),
        action_digest: digest_json(action).ok(),
        output_digest: None,
        output_bytes: 0,
        file_size_at_open: None,
        file_device: None,
        file_inode: None,
        file_link_count: None,
        file_uid: None,
        file_mode: None,
        file_mtime_seconds: None,
        file_mtime_nanoseconds: None,
        principal_id: None,
        authorized_at_unix_ms: None,
        authorization_receipt_sha256: None,
        input_snapshot_entry_blake3: None,
        input_snapshot_verification_receipt_blake3: None,
        status: SkillStepStatus::Rejected,
        error: Some(error),
    }
}

fn failed_step(
    index: usize,
    operation: &str,
    path: &str,
    action: &ActionIR,
    error: String,
) -> SkillStepReceiptV1 {
    SkillStepReceiptV1 {
        step_index: index,
        operation: operation.into(),
        relative_path: path.into(),
        action_digest: digest_json(action).ok(),
        output_digest: None,
        output_bytes: 0,
        file_size_at_open: None,
        file_device: None,
        file_inode: None,
        file_link_count: None,
        file_uid: None,
        file_mode: None,
        file_mtime_seconds: None,
        file_mtime_nanoseconds: None,
        principal_id: None,
        authorized_at_unix_ms: None,
        authorization_receipt_sha256: None,
        input_snapshot_entry_blake3: None,
        input_snapshot_verification_receipt_blake3: None,
        status: SkillStepStatus::Failed,
        error: Some(error),
    }
}

/// Capture identity from the already-open descriptor. These values identify
/// the object actually opened; they are not, by themselves, proof that it is
/// an approved immutable input (the host must compare against its manifest).
fn opened_file_identity(file: &std::fs::File) -> std::io::Result<SkillOpenedFileIdentityV1> {
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "opened skill input is not a regular file",
        ));
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Ok(SkillOpenedFileIdentityV1 {
            size: metadata.len(),
            device: Some(metadata.dev()),
            inode: Some(metadata.ino()),
            link_count: Some(metadata.nlink()),
            uid: Some(metadata.uid()),
            mode: Some(metadata.mode()),
            mtime_seconds: Some(metadata.mtime()),
            mtime_nanoseconds: Some(metadata.mtime_nsec()),
        })
    }

    #[cfg(not(unix))]
    {
        Ok(SkillOpenedFileIdentityV1 {
            size: metadata.len(),
            device: None,
            inode: None,
            link_count: None,
            uid: None,
            mode: None,
            mtime_seconds: None,
            mtime_nanoseconds: None,
        })
    }
}

fn attach_file_identity(
    receipt: &mut SkillStepReceiptV1,
    identity: &SkillOpenedFileIdentityV1,
) {
    receipt.file_size_at_open = Some(identity.size);
    receipt.file_device = identity.device;
    receipt.file_inode = identity.inode;
    receipt.file_link_count = identity.link_count;
    receipt.file_uid = identity.uid;
    receipt.file_mode = identity.mode;
    receipt.file_mtime_seconds = identity.mtime_seconds;
    receipt.file_mtime_nanoseconds = identity.mtime_nanoseconds;
}

fn attach_authorization_receipt(
    receipt: &mut SkillStepReceiptV1,
    invocation: &SkillInvocationV1,
    authorization_receipt_sha256: &str,
) {
    receipt.principal_id = Some(invocation.principal_id.clone());
    receipt.authorized_at_unix_ms = Some(invocation.now_unix_ms);
    receipt.authorization_receipt_sha256 = Some(authorization_receipt_sha256.to_string());
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    struct TestQualificationAuthority {
        accept: bool,
        artifact_sha256_override: Option<String>,
        recipe_digest_override: Option<String>,
        invocation_override: Option<SkillInvocationV1>,
    }

    fn claims(
        recipe: &SkillRecipeV1,
        reference: &SkillQualificationReferenceV1,
        artifact_sha256: Option<String>,
        recipe_digest: Option<String>,
    ) -> VerifiedSkillClaimsV1 {
        VerifiedSkillClaimsV1 {
            artifact_sha256: artifact_sha256
                .unwrap_or_else(|| reference.artifact_sha256.clone()),
            recipe_digest_blake3: recipe_digest
                .unwrap_or_else(|| recipe.recipe_digest().unwrap()),
            test_harness_sha256: "b".repeat(64),
            verifier_id: "independent-fixture-verifier".into(),
            verification_receipt_sha256: "c".repeat(64),
            qualification_policy_sha256: "d".repeat(64),
            evaluator_identity: "independent-fixture-evaluator".into(),
        }
    }

    fn fixture_input_snapshot_verification(
        invocation: &SkillInvocationV1,
        relative_path: &str,
        opened_file: &SkillOpenedFileIdentityV1,
        content_digest_blake3: &str,
    ) -> Result<SkillInputSnapshotVerificationV1, String> {
        if relative_path == "inputs/unlisted.csv" {
            return Err("fixture input snapshot manifest contains no such entry".into());
        }
        if !is_digest(&invocation.input_snapshot_manifest_sha256)
            || relative_path.trim().is_empty()
            || !is_digest(content_digest_blake3)
            || matches!(opened_file.link_count, Some(count) if count != 1)
        {
            return Err("fixture input snapshot entry failed validation".into());
        }

        let identity_bytes = serde_json::to_vec(opened_file).map_err(|error| error.to_string())?;
        let mut entry_hasher = blake3::Hasher::new();
        entry_hasher.update(b"luminous:test-input-snapshot-entry:v1\0");
        entry_hasher.update(invocation.input_snapshot_manifest_sha256.as_bytes());
        entry_hasher.update(relative_path.as_bytes());
        entry_hasher.update(content_digest_blake3.as_bytes());
        entry_hasher.update(&identity_bytes);
        let manifest_entry_blake3 = entry_hasher.finalize().to_hex().to_string();
        let verification_receipt_blake3 =
            blake3::hash(manifest_entry_blake3.as_bytes()).to_hex().to_string();

        let mut verification = SkillInputSnapshotVerificationV1 {
            snapshot_manifest_sha256: invocation.input_snapshot_manifest_sha256.clone(),
            manifest_entry_blake3,
            verification_receipt_blake3,
        };
        if relative_path == "inputs/wrong-manifest.csv" {
            // Simulate a syntactically valid host response bound to another
            // snapshot; the runtime must reject it rather than trust the digest.
            verification.snapshot_manifest_sha256 = "9".repeat(64);
        }
        Ok(verification)
    }

    impl QualificationAuthority for TestQualificationAuthority {
        fn current_time_unix_ms(&self) -> Result<u64, String> {
            Ok(self
                .invocation_override
                .as_ref()
                .map(|context| context.now_unix_ms)
                .unwrap_or_else(|| invocation().now_unix_ms))
        }

        fn resolve_invocation_context(
            &self,
            recipe: &SkillRecipeV1,
            grant: &ReadOnlySkillGrant,
        ) -> Result<SkillInvocationV1, String> {
            if !self.accept {
                return Err("test host invocation context revoked".into());
            }
            if let Some(context) = &self.invocation_override {
                return Ok(context.clone());
            }
            let mut context = invocation();
            context.scope_id = grant.scope_id.clone();
            context.current_dependencies = recipe.dependencies.clone();
            Ok(context)
        }

        fn verify(
            &self,
            recipe: &SkillRecipeV1,
            reference: &SkillQualificationReferenceV1,
            now_unix_ms: u64,
        ) -> Result<VerifiedSkillClaimsV1, String> {
            if !self.accept {
                return Err("test authority rejected or revoked the qualification".into());
            }
            if now_unix_ms >= 5_000 {
                return Err("canonical artifact is stale and requires revalidation".into());
            }
            Ok(claims(
                recipe,
                reference,
                self.artifact_sha256_override.clone(),
                self.recipe_digest_override.clone(),
            ))
        }

        fn verify_input_snapshot_entry(
            &self,
            _recipe: &SkillRecipeV1,
            invocation: &SkillInvocationV1,
            relative_path: &str,
            opened_file: &SkillOpenedFileIdentityV1,
            content_digest_blake3: &str,
        ) -> Result<SkillInputSnapshotVerificationV1, String> {
            fixture_input_snapshot_verification(
                invocation,
                relative_path,
                opened_file,
                content_digest_blake3,
            )
        }

        fn authorize_read_only_grant(
            &self,
            _recipe: &SkillRecipeV1,
            _reference: &SkillQualificationReferenceV1,
            grant: &ReadOnlySkillGrant,
            invocation: &SkillInvocationV1,
        ) -> Result<String, String> {
            if !self.accept {
                return Err("test capability grant revoked".into());
            }
            if grant.grant_id != "readonly-grant-fixture-001"
                || grant.grant_sha256 != "e".repeat(64)
                || invocation.principal_id != "scientific-agent-fixture"
            {
                return Err("grant is not present in the test host capability ledger".into());
            }
            Ok("f".repeat(64))
        }
    }

    struct MutableTestQualificationAuthority {
        accept: Arc<std::sync::atomic::AtomicBool>,
    }

    impl QualificationAuthority for MutableTestQualificationAuthority {
        fn current_time_unix_ms(&self) -> Result<u64, String> {
            Ok(invocation().now_unix_ms)
        }

        fn resolve_invocation_context(
            &self,
            recipe: &SkillRecipeV1,
            grant: &ReadOnlySkillGrant,
        ) -> Result<SkillInvocationV1, String> {
            // Invocation identity/context remains resolvable after revocation;
            // the verifier and grant ledger below are the authoritative gates.
            let mut context = invocation();
            context.scope_id = grant.scope_id.clone();
            context.current_dependencies = recipe.dependencies.clone();
            Ok(context)
        }

        fn verify(
            &self,
            recipe: &SkillRecipeV1,
            reference: &SkillQualificationReferenceV1,
            now_unix_ms: u64,
        ) -> Result<VerifiedSkillClaimsV1, String> {
            if self.accept.load(std::sync::atomic::Ordering::SeqCst) && now_unix_ms < 5_000 {
                Ok(claims(recipe, reference, None, None))
            } else {
                Err("test authority revoked or expired the qualification".into())
            }
        }

        fn verify_input_snapshot_entry(
            &self,
            _recipe: &SkillRecipeV1,
            invocation: &SkillInvocationV1,
            relative_path: &str,
            opened_file: &SkillOpenedFileIdentityV1,
            content_digest_blake3: &str,
        ) -> Result<SkillInputSnapshotVerificationV1, String> {
            fixture_input_snapshot_verification(
                invocation,
                relative_path,
                opened_file,
                content_digest_blake3,
            )
        }

        fn authorize_read_only_grant(
            &self,
            _recipe: &SkillRecipeV1,
            _reference: &SkillQualificationReferenceV1,
            grant: &ReadOnlySkillGrant,
            invocation: &SkillInvocationV1,
        ) -> Result<String, String> {
            if self.accept.load(std::sync::atomic::Ordering::SeqCst)
                && grant.grant_id == "readonly-grant-fixture-001"
                && grant.grant_sha256 == "e".repeat(64)
                && invocation.principal_id == "scientific-agent-fixture"
            {
                Ok("f".repeat(64))
            } else {
                Err("test capability grant revoked or mismatched".into())
            }
        }
    }

    struct ChangesManifestBetweenSteps {
        context_calls: std::sync::atomic::AtomicUsize,
        change_input_snapshot: bool,
    }

    impl QualificationAuthority for ChangesManifestBetweenSteps {
        fn resolve_invocation_context(
            &self,
            recipe: &SkillRecipeV1,
            grant: &ReadOnlySkillGrant,
        ) -> Result<SkillInvocationV1, String> {
            let call = self
                .context_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let mut context = invocation();
            context.scope_id = grant.scope_id.clone();
            context.current_dependencies = recipe.dependencies.clone();
            if call >= 2 {
                if self.change_input_snapshot {
                    context.input_snapshot_manifest_sha256 = "3".repeat(64);
                } else {
                    context.environment_manifest_sha256 = "2".repeat(64);
                }
            }
            Ok(context)
        }

        fn current_time_unix_ms(&self) -> Result<u64, String> {
            Ok(invocation().now_unix_ms)
        }

        fn verify(
            &self,
            recipe: &SkillRecipeV1,
            reference: &SkillQualificationReferenceV1,
            _now_unix_ms: u64,
        ) -> Result<VerifiedSkillClaimsV1, String> {
            Ok(claims(recipe, reference, None, None))
        }

        fn verify_input_snapshot_entry(
            &self,
            _recipe: &SkillRecipeV1,
            invocation: &SkillInvocationV1,
            relative_path: &str,
            opened_file: &SkillOpenedFileIdentityV1,
            content_digest_blake3: &str,
        ) -> Result<SkillInputSnapshotVerificationV1, String> {
            fixture_input_snapshot_verification(
                invocation,
                relative_path,
                opened_file,
                content_digest_blake3,
            )
        }

        fn authorize_read_only_grant(
            &self,
            _recipe: &SkillRecipeV1,
            _reference: &SkillQualificationReferenceV1,
            grant: &ReadOnlySkillGrant,
            invocation: &SkillInvocationV1,
        ) -> Result<String, String> {
            if grant.grant_id == "readonly-grant-fixture-001"
                && grant.grant_sha256 == "e".repeat(64)
                && invocation.principal_id == "scientific-agent-fixture"
            {
                Ok("f".repeat(64))
            } else {
                Err("test host denied environment-drift fixture grant".into())
            }
        }
    }

    struct RevokesAfterFirstAuthorization {
        active: std::sync::atomic::AtomicBool,
        authorization_calls: std::sync::atomic::AtomicUsize,
    }

    impl QualificationAuthority for RevokesAfterFirstAuthorization {
        fn current_time_unix_ms(&self) -> Result<u64, String> {
            Ok(invocation().now_unix_ms)
        }

        fn resolve_invocation_context(
            &self,
            recipe: &SkillRecipeV1,
            grant: &ReadOnlySkillGrant,
        ) -> Result<SkillInvocationV1, String> {
            if !self.active.load(std::sync::atomic::Ordering::SeqCst) {
                return Err("fixture grant revoked between skill steps".into());
            }
            let mut context = invocation();
            context.scope_id = grant.scope_id.clone();
            context.current_dependencies = recipe.dependencies.clone();
            Ok(context)
        }

        fn verify(
            &self,
            recipe: &SkillRecipeV1,
            reference: &SkillQualificationReferenceV1,
            now_unix_ms: u64,
        ) -> Result<VerifiedSkillClaimsV1, String> {
            if self.active.load(std::sync::atomic::Ordering::SeqCst) && now_unix_ms < 5_000 {
                Ok(claims(recipe, reference, None, None))
            } else {
                Err("fixture qualification revoked between skill steps".into())
            }
        }

        fn verify_input_snapshot_entry(
            &self,
            _recipe: &SkillRecipeV1,
            invocation: &SkillInvocationV1,
            relative_path: &str,
            opened_file: &SkillOpenedFileIdentityV1,
            content_digest_blake3: &str,
        ) -> Result<SkillInputSnapshotVerificationV1, String> {
            fixture_input_snapshot_verification(
                invocation,
                relative_path,
                opened_file,
                content_digest_blake3,
            )
        }

        fn authorize_read_only_grant(
            &self,
            _recipe: &SkillRecipeV1,
            _reference: &SkillQualificationReferenceV1,
            grant: &ReadOnlySkillGrant,
            invocation: &SkillInvocationV1,
        ) -> Result<String, String> {
            if !self.active.load(std::sync::atomic::Ordering::SeqCst)
                || grant.grant_id != "readonly-grant-fixture-001"
                || grant.grant_sha256 != "e".repeat(64)
                || invocation.principal_id != "scientific-agent-fixture"
            {
                return Err("fixture grant revoked or mismatched".into());
            }

            let call = self
                .authorization_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if call == 0 {
                // The first step is already authorized; revocation takes
                // effect before the runtime requests authority for step two.
                self.active.store(false, std::sync::atomic::Ordering::SeqCst);
                Ok("f".repeat(64))
            } else {
                Err("fixture grant revoked between skill steps".into())
            }
        }
    }

    fn runtime(accept: bool) -> ReadOnlySkillRuntime {
        ReadOnlySkillRuntime::new(Arc::new(TestQualificationAuthority {
            accept,
            artifact_sha256_override: None,
            recipe_digest_override: None,
            invocation_override: None,
        }))
    }

    fn runtime_with_invocation(
        accept: bool,
        invocation: SkillInvocationV1,
    ) -> ReadOnlySkillRuntime {
        ReadOnlySkillRuntime::new(Arc::new(TestQualificationAuthority {
            accept,
            artifact_sha256_override: None,
            recipe_digest_override: None,
            invocation_override: Some(invocation),
        }))
    }

    fn qualification_reference() -> SkillQualificationReferenceV1 {
        SkillQualificationReferenceV1 {
            artifact_id: "verified-skill-fixture-001".into(),
            artifact_sha256: "a".repeat(64),
        }
    }

    fn recipe(path: &str) -> SkillRecipeV1 {
        SkillRecipeV1 {
            schema_version: 1,
            skill_id: "read-scientific-input-v1".into(),
            purpose: "Read a pinned scientific input file".into(),
            scope_id: "dataset:fixture-001".into(),
            dependencies: vec![SkillDependencyPin {
                name: "fixture-dataset".into(),
                digest: "d".repeat(64),
            }],
            steps: vec![ReadOnlySkillStep::ReadFile { path: path.into() }],
        }
    }

    fn grant() -> ReadOnlySkillGrant {
        ReadOnlySkillGrant {
            grant_id: "readonly-grant-fixture-001".into(),
            grant_sha256: "e".repeat(64),
            scope_id: "dataset:fixture-001".into(),
            allowed_read_prefixes: vec!["inputs".into()],
            max_steps: 8,
            max_file_bytes: 1024,
            max_total_output_bytes: 4096,
            minimum_phi_milli: 100,
        }
    }

    fn invocation() -> SkillInvocationV1 {
        SkillInvocationV1 {
            principal_id: "scientific-agent-fixture".into(),
            scope_id: "dataset:fixture-001".into(),
            current_dependencies: vec![SkillDependencyPin {
                name: "fixture-dataset".into(),
                digest: "d".repeat(64),
            }],
            environment_manifest_sha256: "1".repeat(64),
            input_snapshot_manifest_sha256: "2".repeat(64),
            now_unix_ms: 100,
            current_phi: 0.9,
        }
    }

    #[test]
    fn recipe_digest_is_deterministic_and_content_bound() {
        let first = recipe("inputs/data.csv");
        let mut changed = recipe("inputs/other.csv");
        assert_eq!(first.recipe_digest().unwrap(), first.recipe_digest().unwrap());
        assert_ne!(first.recipe_digest().unwrap(), changed.recipe_digest().unwrap());
        changed.purpose.push_str(" changed");
        assert_ne!(first.recipe_digest().unwrap(), changed.recipe_digest().unwrap());
    }

    #[test]
    fn read_grant_rejects_excessive_and_duplicate_prefixes() {
        let mut too_many = grant();
        too_many.allowed_read_prefixes = (0..=MAX_SKILL_READ_PREFIXES)
            .map(|index| format!("inputs/{index}"))
            .collect();
        assert!(too_many.validate().is_err());

        let mut duplicate = grant();
        duplicate.allowed_read_prefixes = vec!["inputs".into(), "inputs".into()];
        assert!(duplicate.validate().is_err());

        let mut oversized_scope = grant();
        oversized_scope.scope_id = "x".repeat(257);
        assert!(oversized_scope.validate().is_err());
    }

    #[test]
    fn qualification_reference_requires_canonical_host_authority() {
        let recipe = recipe("inputs/data.csv");
        let reference = qualification_reference();
        assert!(runtime(true)
            .qualify(recipe.clone(), reference.clone())
            .is_ok());
        assert!(runtime(false)
            .qualify(recipe.clone(), reference.clone())
            .is_err());

        let mismatched_authority = ReadOnlySkillRuntime::new(Arc::new(
            TestQualificationAuthority {
                accept: true,
                artifact_sha256_override: Some("e".repeat(64)),
                recipe_digest_override: None,
                invocation_override: None,
            },
        ));
        assert!(matches!(
            mismatched_authority.qualify(recipe, reference),
            Err(SkillAdmissionError::DigestMismatch { .. })
        ));
    }

    #[test]
    fn qualification_admission_uses_host_clock_not_caller_timestamp() {
        let mut expired_context = invocation();
        expired_context.now_unix_ms = 10_000;

        let authority = runtime_with_invocation(true, expired_context);
        let result = authority.qualify(recipe("inputs/data.csv"), qualification_reference());

        assert!(matches!(
            result,
            Err(SkillAdmissionError::AuthorityRejected(_))
        ));
    }

    #[test]
    fn canonical_artifact_verifier_must_bind_the_exact_typed_recipe() {
        let recipe = recipe("inputs/data.csv");
        let mismatched_authority = ReadOnlySkillRuntime::new(Arc::new(
            TestQualificationAuthority {
                accept: true,
                artifact_sha256_override: None,
                recipe_digest_override: Some("f".repeat(64)),
                invocation_override: None,
            },
        ));
        assert!(matches!(
            mismatched_authority.qualify(recipe, qualification_reference()),
            Err(SkillAdmissionError::RecipeBindingMismatch { .. })
        ));
    }

    #[test]
    fn recipe_rejects_parent_traversal_and_absolute_paths() {
        let authority = runtime(true);
        let traversing = recipe("../secret.txt");
        let reference = qualification_reference();
        assert!(authority.qualify(traversing, reference.clone()).is_err());

        let absolute = recipe("/etc/passwd");
        assert!(authority.qualify(absolute, reference).is_err());
    }

    #[test]
    fn unknown_mutating_or_command_step_fails_deserialization() {
        let command = r#"{"kind":"run_command","program":"cat","args":["inputs/data.csv"]}"#;
        assert!(serde_json::from_str::<ReadOnlySkillStep>(command).is_err());

        let write = r#"{"kind":"write_file","path":"inputs/out.csv","content":"bad"}"#;
        assert!(serde_json::from_str::<ReadOnlySkillStep>(write).is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn read_file_uses_capability_rooted_reader_and_returns_digest_receipt() {
        let sandbox = SandboxRoot::new("skill_runtime_read_ok").unwrap();
        let input_dir = sandbox.root().join("inputs");
        std::fs::create_dir_all(&input_dir).unwrap();
        std::fs::write(input_dir.join("data.csv"), b"x,y\n1,2\n").unwrap();

        let recipe = recipe("inputs/data.csv");
        let skill = runtime(true)
            .qualify(recipe.clone(), qualification_reference())
            .unwrap();
        let result = runtime(true).invoke(
            &skill,
            &grant(),
            &PolicyBundle::restrictive(),
            &sandbox,
        );

        let expected_digest = blake3::hash(b"x,y\n1,2\n").to_hex().to_string();
        assert_eq!(result.receipt.status, SkillRunStatus::Completed);
        assert_eq!(result.receipt.steps.len(), 1);
        assert_eq!(
            result.receipt.steps[0].output_digest.as_deref(),
            Some(expected_digest.as_str())
        );
        assert_eq!(result.outputs[0].bytes, b"x,y\n1,2\n");
        assert_eq!(
            result.receipt.input_snapshot_manifest_sha256,
            "2".repeat(64)
        );
        assert!(result.receipt.steps[0].input_snapshot_entry_blake3.is_some());
        assert!(result.receipt.steps[0].input_snapshot_verification_receipt_blake3.is_some());
        assert!(result.receipt.input_snapshot_verifications_root_blake3.is_some());
        assert_eq!(result.receipt.steps[0].file_size_at_open, Some(b"x,y\n1,2\n".len() as u64));
        #[cfg(unix)]
        {
            assert!(result.receipt.steps[0].file_device.is_some());
            assert!(result.receipt.steps[0].file_inode.is_some());
            assert_eq!(result.receipt.steps[0].file_link_count, Some(1));
            assert!(result.receipt.steps[0].file_uid.is_some());
            assert!(result.receipt.steps[0].file_mtime_seconds.is_some());
            assert!(result.receipt.steps[0].file_mtime_nanoseconds.is_some());
            assert!(result.receipt.steps[0].file_mode.is_some());
        }
        assert_eq!(result.receipt.execution_mode, "read_only_observed");
        assert_eq!(
            result.receipt.steps[0].authorization_receipt_sha256.as_deref(),
            Some("f".repeat(64).as_str())
        );
        assert_eq!(result.receipt.policy_digest, digest_json(&{
            let mut policy = PolicyBundle::restrictive();
            policy.capabilities.filesystem.write_patterns.clear();
            policy.capabilities.shell.allowed_programs.clear();
            policy.capabilities.network.enabled = false;
            policy.capabilities.network.allowed_hosts.clear();
            policy.capabilities.network.allowed_ports.clear();
            policy
        }).unwrap());
        assert!(result.receipt.capability_authorization_receipts_root_blake3.is_some());
        assert!(result.receipt.receipt_digest().is_ok());
    }

    #[test]
    fn scope_dependency_and_stale_artifact_mismatches_reject_before_read() {
        let sandbox = SandboxRoot::new("skill_runtime_scope").unwrap();
        let recipe = recipe("inputs/data.csv");
        let skill = runtime(true)
            .qualify(recipe.clone(), qualification_reference())
            .unwrap();

        let mut wrong_scope = invocation();
        wrong_scope.scope_id = "dataset:other".into();
        let scope_result = runtime_with_invocation(true, wrong_scope).invoke(
            &skill,
            &grant(),
            &PolicyBundle::restrictive(),
            &sandbox,
        );
        assert_eq!(scope_result.receipt.status, SkillRunStatus::Rejected);
        assert!(scope_result.outputs.is_empty());

        let mut wrong_deps = invocation();
        wrong_deps.current_dependencies[0].digest = "e".repeat(64);
        let dependency_result = runtime_with_invocation(true, wrong_deps).invoke(
            &skill,
            &grant(),
            &PolicyBundle::restrictive(),
            &sandbox,
        );
        assert_eq!(dependency_result.receipt.status, SkillRunStatus::Rejected);
        assert!(dependency_result.outputs.is_empty());

        let mut expired = invocation();
        expired.now_unix_ms = 10_000;
        let expiry_result = runtime_with_invocation(true, expired).invoke(
            &skill,
            &grant(),
            &PolicyBundle::restrictive(),
            &sandbox,
        );
        assert_eq!(expiry_result.receipt.status, SkillRunStatus::Rejected);
        assert!(expiry_result.outputs.is_empty());
    }

    #[test]
    fn host_path_prefix_grant_blocks_out_of_scope_file() {
        let sandbox = SandboxRoot::new("skill_runtime_path_grant").unwrap();
        let recipe = recipe("inputs/data.csv");
        let skill = runtime(true)
            .qualify(recipe.clone(), qualification_reference())
            .unwrap();
        let mut restricted_grant = grant();
        restricted_grant.allowed_read_prefixes = vec!["metadata".into()];
        let result = runtime(true).invoke(
            &skill,
            &restricted_grant,
            &PolicyBundle::restrictive(),
            &sandbox,
        );
        assert_eq!(result.receipt.status, SkillRunStatus::Rejected);
        assert!(result.receipt.error.as_deref().unwrap().contains("path"));
        assert!(result.outputs.is_empty());
    }

    #[test]
    fn host_authority_rejects_unissued_capability_grant() {
        let sandbox = SandboxRoot::new("skill_runtime_unissued_grant").unwrap();
        let recipe = recipe("inputs/data.csv");
        let skill = runtime(true)
            .qualify(recipe.clone(), qualification_reference())
            .unwrap();
        let mut unissued = grant();
        unissued.grant_id = "agent-invented-grant".into();
        let result = runtime(true).invoke(
            &skill,
            &unissued,
            &PolicyBundle::restrictive(),
            &sandbox,
        );
        assert_eq!(result.receipt.status, SkillRunStatus::Rejected);
        assert!(result.receipt.error.as_deref().unwrap().contains("capability grant rejected"));
        assert!(result.outputs.is_empty());
    }

    #[test]
    fn policy_denial_is_recorded_as_rejection_not_success() {
        let sandbox = SandboxRoot::new("skill_runtime_policy_deny").unwrap();
        let input_dir = sandbox.root().join("inputs");
        std::fs::create_dir_all(&input_dir).unwrap();
        std::fs::write(input_dir.join("data.csv"), b"data").unwrap();

        let recipe = recipe("inputs/data.csv");
        let skill = runtime(true)
            .qualify(recipe.clone(), qualification_reference())
            .unwrap();
        let mut deny_policy = PolicyBundle::restrictive();
        deny_policy.capabilities.filesystem.read_patterns.clear();
        let result = runtime(true).invoke(
            &skill,
            &grant(),
            &deny_policy,
            &sandbox,
        );

        assert_eq!(result.receipt.status, SkillRunStatus::Rejected);
        assert_eq!(result.receipt.steps[0].status, SkillStepStatus::Rejected);
        assert!(result.outputs.is_empty());
    }

    #[test]
    fn revoked_artifact_is_rechecked_at_invocation() {
        let sandbox = SandboxRoot::new("skill_runtime_revoked").unwrap();
        let recipe = recipe("inputs/data.csv");
        let accept = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let authority = Arc::new(MutableTestQualificationAuthority {
            accept: accept.clone(),
        });
        let runtime = ReadOnlySkillRuntime::new(authority);
        let skill = runtime
            .qualify(recipe.clone(), qualification_reference())
            .unwrap();

        // The same authority instance changes state after admission. The
        // invocation must re-check its current revocation state.
        accept.store(false, std::sync::atomic::Ordering::SeqCst);
        let result = runtime.invoke(
            &skill,
            &grant(),
            &PolicyBundle::restrictive(),
            &sandbox,
        );
        assert_eq!(result.receipt.status, SkillRunStatus::Rejected);
        assert!(result.receipt.error.as_deref().unwrap().contains("revoked"));
    }

    #[cfg(unix)]
    #[test]
    fn hard_linked_skill_input_is_rejected() {
        use std::fs::hard_link;

        let sandbox = SandboxRoot::new(&format!(
            "skill_runtime_hardlink_{}",
            Uuid::new_v4()
        ))
        .unwrap();
        let inputs = sandbox.root().join("inputs");
        std::fs::create_dir_all(&inputs).unwrap();

        let outside = sandbox
            .root()
            .parent()
            .unwrap()
            .join(format!("external-input-{}.txt", Uuid::new_v4()));
        std::fs::write(&outside, b"outside object").unwrap();
        hard_link(&outside, inputs.join("alias.txt")).unwrap();

        let runtime = runtime(true);
        let skill = runtime
            .qualify(recipe("inputs/alias.txt"), qualification_reference())
            .unwrap();
        let result = runtime.invoke(
            &skill,
            &grant(),
            &PolicyBundle::restrictive(),
            &sandbox,
        );

        assert_eq!(result.receipt.status, SkillRunStatus::Rejected);
        assert_eq!(result.receipt.steps.len(), 1);
        assert_eq!(result.receipt.steps[0].status, SkillStepStatus::Rejected);
        assert_eq!(result.receipt.steps[0].file_link_count, Some(2));
        assert!(result.outputs.is_empty());
        let _ = std::fs::remove_file(outside);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn host_input_snapshot_rejects_unlisted_file_before_output_is_returned() {
        let sandbox = SandboxRoot::new(&format!(
            "skill_runtime_unlisted_snapshot_{}",
            Uuid::new_v4()
        ))
        .unwrap();
        let inputs = sandbox.root().join("inputs");
        std::fs::create_dir_all(&inputs).unwrap();
        std::fs::write(inputs.join("unlisted.csv"), b"not in the approved snapshot").unwrap();

        let runtime = runtime(true);
        let skill = runtime
            .qualify(recipe("inputs/unlisted.csv"), qualification_reference())
            .unwrap();

        let result = runtime.invoke(
            &skill,
            &grant(),
            &PolicyBundle::restrictive(),
            &sandbox,
        );

        assert_eq!(result.receipt.status, SkillRunStatus::Rejected);
        assert_eq!(result.receipt.steps.len(), 1);
        assert_eq!(result.receipt.steps[0].status, SkillStepStatus::Rejected);
        assert!(result.receipt.steps[0].input_snapshot_entry_blake3.is_none());
        assert!(result.receipt.steps[0].input_snapshot_verification_receipt_blake3.is_none());
        assert!(result.receipt.error.as_deref().unwrap().contains("input snapshot"));
        assert!(result.outputs.is_empty());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn environment_manifest_change_between_steps_blocks_the_next_read() {
        let sandbox = SandboxRoot::new(&format!(
            "skill_runtime_manifest_drift_{}",
            Uuid::new_v4()
        ))
        .unwrap();
        let inputs = sandbox.root().join("inputs");
        std::fs::create_dir_all(&inputs).unwrap();
        std::fs::write(inputs.join("first.csv"), b"first").unwrap();
        std::fs::write(inputs.join("second.csv"), b"second").unwrap();

        let mut recipe = recipe("inputs/first.csv");
        recipe.steps = vec![
            ReadOnlySkillStep::ReadFile {
                path: "inputs/first.csv".into(),
            },
            ReadOnlySkillStep::ReadFile {
                path: "inputs/second.csv".into(),
            },
        ];

        let runtime = ReadOnlySkillRuntime::new(Arc::new(ChangesManifestBetweenSteps {
            context_calls: std::sync::atomic::AtomicUsize::new(0),
            change_input_snapshot: false,
        }));
        let skill = runtime
            .qualify(recipe, qualification_reference())
            .unwrap();

        let result = runtime.invoke(
            &skill,
            &grant(),
            &PolicyBundle::restrictive(),
            &sandbox,
        );

        assert_eq!(result.receipt.environment_manifest_sha256, "1".repeat(64));
        assert_eq!(result.receipt.status, SkillRunStatus::Rejected);
        assert_eq!(result.receipt.steps.len(), 2);
        assert_eq!(result.receipt.steps[0].status, SkillStepStatus::Completed);
        assert!(result.receipt.steps[0].authorization_receipt_sha256.is_some());
        assert_eq!(result.receipt.steps[1].status, SkillStepStatus::Rejected);
        assert!(result.receipt.steps[1].authorization_receipt_sha256.is_none());
        assert!(result.receipt.error.as_deref().unwrap().contains("environment manifest"));
        assert_eq!(result.outputs.len(), 1);
        assert_eq!(result.outputs[0].bytes, b"first");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn host_input_snapshot_rejects_verification_bound_to_wrong_manifest() {
        let sandbox = SandboxRoot::new(&format!(
            "skill_runtime_wrong_snapshot_binding_{}",
            Uuid::new_v4()
        ))
        .unwrap();
        let inputs = sandbox.root().join("inputs");
        std::fs::create_dir_all(&inputs).unwrap();
        std::fs::write(inputs.join("wrong-manifest.csv"), b"manifest binding mismatch").unwrap();

        let runtime = runtime(true);
        let skill = runtime
            .qualify(recipe("inputs/wrong-manifest.csv"), qualification_reference())
            .unwrap();
        let result = runtime.invoke(
            &skill,
            &grant(),
            &PolicyBundle::restrictive(),
            &sandbox,
        );

        assert_eq!(result.receipt.status, SkillRunStatus::Rejected);
        assert_eq!(result.receipt.steps.len(), 1);
        assert_eq!(result.receipt.steps[0].status, SkillStepStatus::Rejected);
        assert!(result.receipt.steps[0].input_snapshot_entry_blake3.is_none());
        assert!(result.outputs.is_empty());
        assert!(result.receipt.error.as_deref().unwrap().contains("input-snapshot"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn input_snapshot_manifest_change_between_steps_blocks_the_next_read() {
        let sandbox = SandboxRoot::new(&format!(
            "skill_runtime_input_snapshot_drift_{}",
            Uuid::new_v4()
        ))
        .unwrap();
        let inputs = sandbox.root().join("inputs");
        std::fs::create_dir_all(&inputs).unwrap();
        std::fs::write(inputs.join("first.csv"), b"first").unwrap();
        std::fs::write(inputs.join("second.csv"), b"second").unwrap();

        let mut recipe = recipe("inputs/first.csv");
        recipe.steps = vec![
            ReadOnlySkillStep::ReadFile {
                path: "inputs/first.csv".into(),
            },
            ReadOnlySkillStep::ReadFile {
                path: "inputs/second.csv".into(),
            },
        ];

        let runtime = ReadOnlySkillRuntime::new(Arc::new(ChangesManifestBetweenSteps {
            context_calls: std::sync::atomic::AtomicUsize::new(0),
            change_input_snapshot: true,
        }));
        let skill = runtime
            .qualify(recipe, qualification_reference())
            .unwrap();

        let result = runtime.invoke(
            &skill,
            &grant(),
            &PolicyBundle::restrictive(),
            &sandbox,
        );

        assert_eq!(
            result.receipt.input_snapshot_manifest_sha256,
            "2".repeat(64)
        );
        assert_eq!(result.receipt.status, SkillRunStatus::Rejected);
        assert_eq!(result.receipt.steps.len(), 2);
        assert_eq!(result.receipt.steps[0].status, SkillStepStatus::Completed);
        assert!(result.receipt.steps[0].input_snapshot_entry_blake3.is_some());
        assert_eq!(result.receipt.steps[1].status, SkillStepStatus::Rejected);
        assert!(result.receipt.steps[1].input_snapshot_entry_blake3.is_none());
        assert!(result.outputs.len() == 1);
        assert_eq!(result.outputs[0].bytes, b"first");
        assert!(result.receipt.error.as_deref().unwrap().contains("input snapshot manifest"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn grant_revocation_between_steps_blocks_the_next_read() {
        let sandbox = SandboxRoot::new(&format!(
            "skill_runtime_midrun_revocation_{}",
            Uuid::new_v4()
        ))
        .unwrap();
        let inputs = sandbox.root().join("inputs");
        std::fs::create_dir_all(&inputs).unwrap();
        std::fs::write(inputs.join("first.csv"), b"first").unwrap();
        std::fs::write(inputs.join("second.csv"), b"second").unwrap();

        let mut recipe = recipe("inputs/first.csv");
        recipe.steps = vec![
            ReadOnlySkillStep::ReadFile {
                path: "inputs/first.csv".into(),
            },
            ReadOnlySkillStep::ReadFile {
                path: "inputs/second.csv".into(),
            },
        ];

        let authority = Arc::new(RevokesAfterFirstAuthorization {
            active: std::sync::atomic::AtomicBool::new(true),
            authorization_calls: std::sync::atomic::AtomicUsize::new(0),
        });
        let runtime = ReadOnlySkillRuntime::new(authority);
        let skill = runtime
            .qualify(recipe, qualification_reference())
            .unwrap();

        let result = runtime.invoke(
            &skill,
            &grant(),
            &PolicyBundle::restrictive(),
            &sandbox,
        );

        assert_eq!(result.receipt.status, SkillRunStatus::Rejected);
        assert_eq!(result.receipt.steps.len(), 2);
        assert_eq!(result.receipt.steps[0].status, SkillStepStatus::Completed);
        assert_eq!(
            result.receipt.steps[0].authorization_receipt_sha256.as_deref(),
            Some("f".repeat(64).as_str())
        );
        assert_eq!(result.receipt.steps[1].status, SkillStepStatus::Rejected);
        assert!(result.receipt.steps[1].authorization_receipt_sha256.is_none());
        assert_eq!(result.outputs.len(), 1);
        assert_eq!(result.outputs[0].bytes, b"first");
        assert!(result.receipt.capability_authorization_receipts_root_blake3.is_some());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn openat2_rejects_final_and_intermediate_symlinks_and_traversal() {
        use std::os::unix::fs::symlink;

        let sandbox = SandboxRoot::new(&format!(
            "skill_runtime_openat2_{}",
            Uuid::new_v4()
        ))
        .unwrap();
        let inputs = sandbox.root().join("inputs");
        let real_dir = inputs.join("real");
        std::fs::create_dir_all(&real_dir).unwrap();
        std::fs::write(inputs.join("real.csv"), b"inside").unwrap();
        std::fs::write(real_dir.join("data.csv"), b"inside-dir").unwrap();

        // Both links resolve to objects still inside the sandbox. They must
        // nevertheless be rejected by the no-symlink execution contract.
        symlink("real.csv", inputs.join("alias.csv")).unwrap();
        symlink("real", inputs.join("alias-dir")).unwrap();

        assert!(sandbox
            .open_skill_read(Path::new("inputs/alias.csv"))
            .is_err());
        assert!(sandbox
            .open_skill_read(Path::new("inputs/alias-dir/data.csv"))
            .is_err());
        assert!(sandbox
            .open_skill_read(Path::new("inputs/../inputs/real.csv"))
            .is_err());

        let mut opened = sandbox
            .open_skill_read(Path::new("inputs/real.csv"))
            .unwrap();
        let mut bytes = Vec::new();
        opened.read_to_end(&mut bytes).unwrap();
        assert_eq!(bytes, b"inside");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn openat2_uses_the_pinned_root_after_path_replacement() {
        let sandbox = SandboxRoot::new(&format!(
            "skill_runtime_root_pin_{}",
            Uuid::new_v4()
        ))
        .unwrap();
        let original_root = sandbox.root().to_path_buf();
        let moved_root = original_root.with_file_name(format!(
            "skill_runtime_root_pin_moved_{}",
            Uuid::new_v4()
        ));

        let original_inputs = original_root.join("inputs");
        std::fs::create_dir_all(&original_inputs).unwrap();
        std::fs::write(original_inputs.join("data.txt"), b"original-root").unwrap();

        std::fs::rename(&original_root, &moved_root).unwrap();
        let replacement_inputs = original_root.join("inputs");
        std::fs::create_dir_all(&replacement_inputs).unwrap();
        std::fs::write(replacement_inputs.join("data.txt"), b"replacement-root").unwrap();

        let mut opened = sandbox
            .open_skill_read(Path::new("inputs/data.txt"))
            .unwrap();
        let mut bytes = Vec::new();
        opened.read_to_end(&mut bytes).unwrap();
        assert_eq!(bytes, b"original-root");
    }

    #[test]
    fn bounded_stream_reader_accepts_exact_limit_and_retries_interrupted_reads() {
        struct InterruptOnceReader {
            interrupted: bool,
            inner: std::io::Cursor<Vec<u8>>,
        }

        impl Read for InterruptOnceReader {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                if !self.interrupted {
                    self.interrupted = true;
                    return Err(std::io::Error::from(std::io::ErrorKind::Interrupted));
                }
                self.inner.read(buffer)
            }
        }

        let reader = InterruptOnceReader {
            interrupted: false,
            inner: std::io::Cursor::new(b"0123456789".to_vec()),
        };
        let bytes = read_stream_bounded(reader, 10).unwrap();
        assert_eq!(bytes, b"0123456789");
    }

    #[test]
    fn bounded_stream_reader_stops_at_budget_plus_one() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        struct EndlessReader(Arc<AtomicUsize>);
        impl Read for EndlessReader {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                buffer.fill(b'x');
                self.0.fetch_add(buffer.len(), Ordering::SeqCst);
                Ok(buffer.len())
            }
        }

        let observed = Arc::new(AtomicUsize::new(0));
        let result = read_stream_bounded(EndlessReader(observed.clone()), 10);
        assert!(matches!(
            result,
            Err(error) if error.kind() == std::io::ErrorKind::InvalidData
        ));
        assert_eq!(observed.load(Ordering::SeqCst), 11);
    }

    #[test]
    fn file_size_limit_rejects_before_reading_contents() {
        let sandbox = SandboxRoot::new("skill_runtime_size_limit").unwrap();
        let input_dir = sandbox.root().join("inputs");
        std::fs::create_dir_all(&input_dir).unwrap();
        std::fs::write(input_dir.join("data.csv"), vec![b'x'; 2048]).unwrap();

        let recipe = recipe("inputs/data.csv");
        let skill = runtime(true)
            .qualify(recipe.clone(), qualification_reference())
            .unwrap();
        let mut small_grant = grant();
        small_grant.max_file_bytes = 10;
        let result = runtime(true).invoke(
            &skill,
            &small_grant,
            &PolicyBundle::restrictive(),
            &sandbox,
        );
        assert_eq!(result.receipt.status, SkillRunStatus::Rejected);
        assert!(result.outputs.is_empty());
        assert_eq!(result.receipt.steps[0].status, SkillStepStatus::Rejected);
    }


}
