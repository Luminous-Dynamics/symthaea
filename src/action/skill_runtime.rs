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
//! checks evidence authenticity and revocation. Each read is lowered to
//! ActionIR and executed through SimpleExecutor so existing policy, sandbox
//! and budget checks remain authoritative.
//!
//! Important boundary: this adapter accepts only a reference to the canonical
//! Verified Skill Artifact v1. Artifact signature/lifecycle verification and
//! capability-grant authorization are delegated to the host's
//! QualificationAuthority. Do not implement that authority using data supplied
//! by the skill candidate itself.

use super::{
    ActionIR, ActionOutcome, ExecutionError, PolicyBundle, SandboxRoot, SimpleExecutor,
};
use serde::{Deserialize, Serialize};
use std::path::{Component, Path, PathBuf};
use thiserror::Error;
use uuid::Uuid;

/// Maximum number of read operations accepted in one recipe.
pub const MAX_SKILL_RECIPE_STEPS: usize = 32;

/// Maximum number of dependency pins in one recipe.
pub const MAX_SKILL_DEPENDENCIES: usize = 64;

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
    fn verify(
        &self,
        recipe: &SkillRecipeV1,
        reference: &SkillQualificationReferenceV1,
        now_unix_ms: u64,
    ) -> Result<VerifiedSkillClaimsV1, String>;

    /// Verify that this exact capability grant was issued by the host ledger
    /// to the invoking principal, is current and has not been revoked. Return
    /// the SHA-256 digest of the immutable authorization event/receipt.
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
        if self.scope_id.trim().is_empty() {
            return Err("capability grant has an empty scope".into());
        }
        if self.allowed_read_prefixes.is_empty() {
            return Err("capability grant has no readable path prefixes".into());
        }
        if self.max_steps == 0 || self.max_steps > MAX_SKILL_RECIPE_STEPS {
            return Err("capability grant max_steps is outside the supported range".into());
        }
        if self.max_file_bytes == 0 || self.max_total_output_bytes == 0 {
            return Err("capability grant output limits must be non-zero".into());
        }
        if self.minimum_phi_milli > 1000 {
            return Err("minimum_phi_milli must be in 0..=1000".into());
        }
        for prefix in &self.allowed_read_prefixes {
            if !is_safe_relative_path(prefix) {
                return Err(format!("invalid read prefix: {prefix}"));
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

/// Current invocation facts. Environment pins are compared exactly with the
/// recipe; a mismatch blocks execution before the first read.
#[derive(Debug, Clone)]
pub struct SkillInvocationV1 {
    /// Authenticated principal initiating this invocation.
    pub principal_id: String,
    pub scope_id: String,
    pub current_dependencies: Vec<SkillDependencyPin>,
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
    pub capability_authorization_receipt_sha256: Option<String>,
    pub principal_id: String,
    pub scope_id: String,
    pub invoked_at_unix_ms: u64,
    pub dependency_digest: String,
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
        now_unix_ms: u64,
    ) -> Result<QualifiedSkill, SkillAdmissionError> {
        recipe.validate()?;
        validate_qualification_reference(&qualification_reference)?;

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
        invocation: &SkillInvocationV1,
        grant: &ReadOnlySkillGrant,
        current_policy: &PolicyBundle,
        sandbox: &SandboxRoot,
    ) -> SkillExecutionResultV1 {
        let recipe_digest = skill
            .recipe
            .recipe_digest()
            .unwrap_or_else(|_| String::new());
        let dependency_digest =
            digest_json(&invocation.current_dependencies).unwrap_or_default();
        let mut read_only_policy = current_policy.clone();
        read_only_policy.capabilities.filesystem.write_patterns.clear();
        read_only_policy.capabilities.shell.allowed_programs.clear();
        read_only_policy.capabilities.network.enabled = false;
        read_only_policy.capabilities.network.allowed_hosts.clear();
        read_only_policy.capabilities.network.allowed_ports.clear();
        let policy_digest = digest_json(&read_only_policy).unwrap_or_default();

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
                capability_authorization_receipt_sha256: None,
                principal_id: invocation.principal_id.clone(),
                scope_id: invocation.scope_id.clone(),
                invoked_at_unix_ms: invocation.now_unix_ms,
                dependency_digest,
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
        match self.qualification_authority.verify(
            &skill.recipe,
            &skill.qualification_reference,
            invocation.now_unix_ms,
        ) {
            Ok(current_claims) if current_claims == skill.verified_claims => {}
            Ok(_) => {
                reject(
                    &mut result,
                    "canonical skill artifact claims changed after admission".into(),
                );
                return result;
            }
            Err(error) => {
                reject(
                    &mut result,
                    format!("canonical skill artifact is stale, revoked or invalid: {error}"),
                );
                return result;
            }
        }
        let authorization_receipt_sha256 = match self.qualification_authority.authorize_read_only_grant(
            &skill.recipe,
            &skill.qualification_reference,
            grant,
            invocation,
        ) {
            Ok(digest) if is_digest(&digest) => digest,
            Ok(_) => {
                reject(
                    &mut result,
                    "capability authority returned an invalid authorization receipt digest".into(),
                );
                return result;
            }
            Err(error) => {
                reject(
                    &mut result,
                    format!("host capability grant rejected: {error}"),
                );
                return result;
            }
        };
        result.receipt.capability_authorization_receipt_sha256 =
            Some(authorization_receipt_sha256);

        for step in &skill.recipe.steps {
            match step {
                ReadOnlySkillStep::ReadFile { path } if !grant.allows_path(path) => {
                    reject(
                        &mut result,
                        format!("path is outside the host read grant: {path}"),
                    );
                    return result;
                }
                ReadOnlySkillStep::ReadFile { .. } => {}
            }
        }

        // The policy digest was captured before admission checks so rejected
        // invocations retain the exact policy context that evaluated them.
        let mut total_output_bytes = 0_u64;
        for (step_index, step) in skill.recipe.steps.iter().enumerate() {
            let ReadOnlySkillStep::ReadFile { path } = step;
            let relative_path = PathBuf::from(path);
            let relative_action = ActionIR::ReadFile {
                path: relative_path.clone(),
                encoding: None,
            };

            // Run the same ActionIR validator used by the normal action path
            // before even checking file metadata.
            if let Err(error) = relative_action.validate(
                &read_only_policy,
                sandbox,
                invocation.current_phi,
            ) {
                result.receipt.steps.push(rejected_step(
                    step_index,
                    "read_file",
                    path,
                    &relative_action,
                    error.to_string(),
                ));
                result.receipt.status = SkillRunStatus::Rejected;
                result.receipt.error = Some("read step rejected by active policy".into());
                return result;
            }

            let canonical_path = match sandbox.validate(&relative_path) {
                Ok(path) => path,
                Err(error) => {
                    result.receipt.steps.push(rejected_step(
                        step_index,
                        "read_file",
                        path,
                        &relative_action,
                        error.to_string(),
                    ));
                    result.receipt.status = SkillRunStatus::Rejected;
                    result.receipt.error = Some("read path rejected by sandbox".into());
                    return result;
                }
            };

            // Pin the canonical in-sandbox path for the executor call rather
            // than resolving the original relative path a second time.
            let action = ActionIR::ReadFile {
                path: canonical_path.clone(),
                encoding: None,
            };
            if let Err(error) = action.validate(
                &read_only_policy,
                sandbox,
                invocation.current_phi,
            ) {
                result.receipt.steps.push(rejected_step(
                    step_index,
                    "read_file",
                    path,
                    &action,
                    error.to_string(),
                ));
                result.receipt.status = SkillRunStatus::Rejected;
                result.receipt.error = Some("canonical read path rejected by active policy".into());
                return result;
            }

            let metadata = match std::fs::metadata(&canonical_path) {
                Ok(metadata) if metadata.is_file() => metadata,
                Ok(_) => {
                    result.receipt.steps.push(rejected_step(
                        step_index,
                        "read_file",
                        path,
                        &action,
                        "target is not a regular file".into(),
                    ));
                    result.receipt.status = SkillRunStatus::Rejected;
                    result.receipt.error = Some("read target is not a regular file".into());
                    return result;
                }
                Err(error) => {
                    result.receipt.steps.push(failed_step(
                        step_index,
                        "read_file",
                        path,
                        &action,
                        error.to_string(),
                    ));
                    result.receipt.status = SkillRunStatus::Failed;
                    result.receipt.error = Some("read target metadata could not be obtained".into());
                    return result;
                }
            };

            let remaining_bytes = grant
                .max_total_output_bytes
                .saturating_sub(total_output_bytes);
            if metadata.len() > grant.max_file_bytes || metadata.len() > remaining_bytes {
                let message = format!(
                    "file size {} exceeds remaining host output budget {} (per-file limit {})",
                    metadata.len(),
                    remaining_bytes,
                    grant.max_file_bytes
                );
                result.receipt.steps.push(rejected_step(
                    step_index,
                    "read_file",
                    path,
                    &action,
                    message,
                ));
                result.receipt.status = SkillRunStatus::Rejected;
                result.receipt.error = Some("read exceeds host output budget".into());
                return result;
            }

            // A fresh executor prevents remembered/dream substitutions from
            // changing the requested ActionIR between skill steps/invocations.
            // ReadFile executes as a real bounded read even in the executor's
            // default command-simulated mode; no command step exists here.
            let mut executor = SimpleExecutor::new();
            match executor.execute(
                &action,
                &read_only_policy,
                sandbox,
                invocation.current_phi,
            ) {
                Ok(execution) => match execution.outcome {
                    ActionOutcome::FileContent(bytes) => {
                        if bytes.len() as u64 > remaining_bytes
                            || bytes.len() as u64 > grant.max_file_bytes
                        {
                            result.receipt.steps.push(rejected_step(
                                step_index,
                                "read_file",
                                path,
                                &action,
                                "file grew beyond the host output budget during read".into(),
                            ));
                            result.receipt.status = SkillRunStatus::Rejected;
                            result.receipt.error =
                                Some("read exceeded host output budget after metadata check".into());
                            return result;
                        }

                        let output_digest = blake3::hash(&bytes).to_hex().to_string();
                        total_output_bytes += bytes.len() as u64;
                        result.receipt.steps.push(SkillStepReceiptV1 {
                            step_index,
                            operation: "read_file".into(),
                            relative_path: path.clone(),
                            action_digest: digest_json(&action).ok(),
                            output_digest: Some(output_digest),
                            output_bytes: bytes.len() as u64,
                            status: SkillStepStatus::Completed,
                            error: None,
                        });
                        result.outputs.push(SkillStepOutputV1 {
                            step_index,
                            relative_path: path.clone(),
                            bytes,
                        });
                    }
                    other => {
                        let message =
                            format!("unexpected executor outcome for read_file: {other:?}");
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
                },
                Err(error) => {
                    let message = error.to_string();
                    let is_policy_rejection = matches!(error, ExecutionError::Policy(_));
                    let step_receipt = if is_policy_rejection {
                        rejected_step(
                            step_index,
                            "read_file",
                            path,
                            &action,
                            message.clone(),
                        )
                    } else {
                        failed_step(
                            step_index,
                            "read_file",
                            path,
                            &action,
                            message.clone(),
                        )
                    };
                    result.receipt.steps.push(step_receipt);
                    result.receipt.status = if is_policy_rejection {
                        SkillRunStatus::Rejected
                    } else {
                        SkillRunStatus::Failed
                    };
                    result.receipt.error = Some(message);
                    return result;
                }
            }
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
    let mut expected = expected.to_vec();
    let mut actual = actual.to_vec();
    expected.sort();
    actual.sort();
    expected == actual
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
        status: SkillStepStatus::Failed,
        error: Some(error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    struct TestQualificationAuthority {
        accept: bool,
        artifact_sha256_override: Option<String>,
        recipe_digest_override: Option<String>,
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

    impl QualificationAuthority for TestQualificationAuthority {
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

    fn runtime(accept: bool) -> ReadOnlySkillRuntime {
        ReadOnlySkillRuntime::new(Arc::new(TestQualificationAuthority {
            accept,
            artifact_sha256_override: None,
            recipe_digest_override: None,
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
    fn qualification_reference_requires_canonical_host_authority() {
        let recipe = recipe("inputs/data.csv");
        let reference = qualification_reference();
        assert!(runtime(true)
            .qualify(recipe.clone(), reference.clone(), 100)
            .is_ok());
        assert!(runtime(false)
            .qualify(recipe.clone(), reference.clone(), 100)
            .is_err());

        let mismatched_authority = ReadOnlySkillRuntime::new(Arc::new(
            TestQualificationAuthority {
                accept: true,
                artifact_sha256_override: Some("e".repeat(64)),
                recipe_digest_override: None,
            },
        ));
        assert!(matches!(
            mismatched_authority.qualify(recipe, reference, 100),
            Err(SkillAdmissionError::DigestMismatch { .. })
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
            },
        ));
        assert!(matches!(
            mismatched_authority.qualify(recipe, qualification_reference(), 100),
            Err(SkillAdmissionError::RecipeBindingMismatch { .. })
        ));
    }

    #[test]
    fn recipe_rejects_parent_traversal_and_absolute_paths() {
        let authority = runtime(true);
        let traversing = recipe("../secret.txt");
        let reference = qualification_reference();
        assert!(authority.qualify(traversing, reference, 100).is_err());

        let mut absolute = recipe("/etc/passwd");
        let envelope = qualification_reference();
        assert!(authority.qualify(absolute.clone(), reference, 100).is_err());
        absolute.steps.clear();
    }

    #[test]
    fn unknown_mutating_or_command_step_fails_deserialization() {
        let command = r#"{"kind":"run_command","program":"cat","args":["inputs/data.csv"]}"#;
        assert!(serde_json::from_str::<ReadOnlySkillStep>(command).is_err());

        let write = r#"{"kind":"write_file","path":"inputs/out.csv","content":"bad"}"#;
        assert!(serde_json::from_str::<ReadOnlySkillStep>(write).is_err());
    }

    #[test]
    fn read_file_uses_policy_executor_and_returns_digest_receipt() {
        let sandbox = SandboxRoot::new("skill_runtime_read_ok").unwrap();
        let input_dir = sandbox.root().join("inputs");
        std::fs::create_dir_all(&input_dir).unwrap();
        std::fs::write(input_dir.join("data.csv"), b"x,y\n1,2\n").unwrap();

        let recipe = recipe("inputs/data.csv");
        let skill = runtime(true)
            .qualify(recipe.clone(), qualification_reference(), 100)
            .unwrap();
        let result = runtime(true).invoke(
            &skill,
            &invocation(),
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
        assert_eq!(result.receipt.execution_mode, "read_only_observed");
        assert_eq!(
            result.receipt.capability_authorization_receipt_sha256.as_deref(),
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
        assert!(result.receipt.receipt_digest().is_ok());
    }

    #[test]
    fn scope_dependency_and_stale_artifact_mismatches_reject_before_read() {
        let sandbox = SandboxRoot::new("skill_runtime_scope").unwrap();
        let recipe = recipe("inputs/data.csv");
        let skill = runtime(true)
            .qualify(recipe.clone(), qualification_reference(), 100)
            .unwrap();

        let mut wrong_scope = invocation();
        wrong_scope.scope_id = "dataset:other".into();
        let scope_result = runtime(true).invoke(
            &skill,
            &wrong_scope,
            &grant(),
            &PolicyBundle::restrictive(),
            &sandbox,
        );
        assert_eq!(scope_result.receipt.status, SkillRunStatus::Rejected);
        assert!(scope_result.outputs.is_empty());

        let mut wrong_deps = invocation();
        wrong_deps.current_dependencies[0].digest = "e".repeat(64);
        let dependency_result = runtime(true).invoke(
            &skill,
            &wrong_deps,
            &grant(),
            &PolicyBundle::restrictive(),
            &sandbox,
        );
        assert_eq!(dependency_result.receipt.status, SkillRunStatus::Rejected);
        assert!(dependency_result.outputs.is_empty());

        let mut expired = invocation();
        expired.now_unix_ms = 10_000;
        let expiry_result = runtime(true).invoke(
            &skill,
            &expired,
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
            .qualify(recipe.clone(), qualification_reference(), 100)
            .unwrap();
        let mut restricted_grant = grant();
        restricted_grant.allowed_read_prefixes = vec!["metadata".into()];
        let result = runtime(true).invoke(
            &skill,
            &invocation(),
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
            .qualify(recipe.clone(), qualification_reference(), 100)
            .unwrap();
        let mut unissued = grant();
        unissued.grant_id = "agent-invented-grant".into();
        let result = runtime(true).invoke(
            &skill,
            &invocation(),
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
            .qualify(recipe.clone(), qualification_reference(), 100)
            .unwrap();
        let mut deny_policy = PolicyBundle::restrictive();
        deny_policy.capabilities.filesystem.read_patterns.clear();
        let result = runtime(true).invoke(
            &skill,
            &invocation(),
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
            .qualify(recipe.clone(), qualification_reference(), 100)
            .unwrap();

        // The same authority instance changes state after admission. The
        // invocation must re-check its current revocation state.
        accept.store(false, std::sync::atomic::Ordering::SeqCst);
        let result = runtime.invoke(
            &skill,
            &invocation(),
            &grant(),
            &PolicyBundle::restrictive(),
            &sandbox,
        );
        assert_eq!(result.receipt.status, SkillRunStatus::Rejected);
        assert!(result.receipt.error.as_deref().unwrap().contains("revoked"));
    }

    #[test]
    fn file_size_limit_rejects_before_reading_contents() {
        let sandbox = SandboxRoot::new("skill_runtime_size_limit").unwrap();
        let input_dir = sandbox.root().join("inputs");
        std::fs::create_dir_all(&input_dir).unwrap();
        std::fs::write(input_dir.join("data.csv"), vec![b'x'; 2048]).unwrap();

        let recipe = recipe("inputs/data.csv");
        let skill = runtime(true)
            .qualify(recipe.clone(), qualification_reference(), 100)
            .unwrap();
        let mut small_grant = grant();
        small_grant.max_file_bytes = 10;
        let result = runtime(true).invoke(
            &skill,
            &invocation(),
            &small_grant,
            &PolicyBundle::restrictive(),
            &sandbox,
        );
        assert_eq!(result.receipt.status, SkillRunStatus::Rejected);
        assert!(result.outputs.is_empty());
        assert_eq!(result.receipt.steps[0].status, SkillStepStatus::Rejected);
    }
}
