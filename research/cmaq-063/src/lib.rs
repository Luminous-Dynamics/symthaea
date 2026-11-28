#![forbid(unsafe_code)]

//! Frozen, fail-closed experiment manifests for the CMAQ qualification track.
//!
//! The manifest identity is the SHA-256 digest of the exact serialized struct
//! payload. Array order is therefore part of the preregistration identity.
//! This crate validates the declared grid and provenance contract; it does not
//! establish statistical validity of any monitor or generated stream.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const MANIFEST_SCHEMA_VERSION: &str = "CMAQ-063-MANIFEST-V1";
pub const SEED_SCHEMA_VERSION: &str = "CMAQ-059-PAIRED-STREAM-SEED-V1";
const MANIFEST_DIGEST_DOMAIN: &[u8] =
    b"LUMINOUS-DYNAMICS/CMAQ-063/FROZEN-MANIFEST/V1\0";

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionTier {
    Smoke,
    Confirmatory,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum IndependenceUnit {
    FullHorizonReplicate,
    SourceCommonCauseBlock,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ScenarioKind {
    Null,
    Alternative,
    NegativeControl,
}

/// Error-control objective for one preregistered comparison table.
/// Different classes are evaluated in separate manifests/leaderboards.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum GuaranteeClass {
    AnytimeFwer,
    AnytimeTypeI,
    FixedHorizonTypeI,
    Fdr,
    SupFdr,
    Eop,
    Arl0Qcd,
    EmpiricalAlertRate,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq, Hash)]
#[serde(deny_unknown_fields)]
pub struct RationalAlpha {
    pub numerator: u64,
    pub denominator: u64,
}

impl RationalAlpha {
    pub fn validate(&self) -> bool {
        self.numerator > 0
            && self.denominator > 1
            && self.numerator < self.denominator
            && gcd(self.numerator, self.denominator) == 1
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ArmDeclaration {
    pub arm_id: String,
    pub method_family: String,
    pub guarantee_class: GuaranteeClass,
    pub commit_sha: String,
    /// Dependency lockfile digest for the exact compiled method source.
    pub dependency_lock_sha256: String,
    /// Runtime image, toolchain and platform identity (e.g. a Nix flake or OCI digest).
    pub runtime_environment_sha256: String,
    /// Content digest of the method's fixed/adaptive policy configuration.
    pub policy_sha256: String,
    pub configuration_sha256: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ScenarioDeclaration {
    pub scenario_id: String,
    pub kind: ScenarioKind,
    pub generator_sha256: String,
    /// Digest of the exact scenario parameters, DGP and PRNG configuration.
    pub scenario_config_sha256: String,
    /// Optional external data/source manifest; null for generated scenarios.
    pub source_data_manifest_sha256: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct QualificationCell {
    pub arm_id: String,
    pub scenario_id: String,
    pub horizon: u64,
    pub alpha: RationalAlpha,
    pub replicates: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct StreamSeedContract {
    pub schema_version: String,
    pub key_fields: Vec<String>,
    pub includes_arm_identity: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct QualificationManifest {
    pub schema_version: String,
    pub experiment_id: String,
    pub execution_tier: ExecutionTier,
    pub independence_unit: IndependenceUnit,
    pub arms: Vec<ArmDeclaration>,
    pub scenarios: Vec<ScenarioDeclaration>,
    pub horizons: Vec<u64>,
    pub alphas: Vec<RationalAlpha>,
    pub cells: Vec<QualificationCell>,
    pub stream_seed_contract: StreamSeedContract,
    pub source_block_manifest_sha256: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManifestIssue {
    pub code: String,
    pub detail: String,
}

impl ManifestIssue {
    fn new(code: &str, detail: impl Into<String>) -> Self {
        Self { code: code.to_string(), detail: detail.into() }
    }
}

impl std::fmt::Display for ManifestIssue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.detail)
    }
}

impl QualificationManifest {
    /// Validates identifiers, immutable provenance, independent-unit semantics,
    /// seed coupling, and completeness of the declared Cartesian experiment grid.
    pub fn validate(&self) -> Result<(), Vec<ManifestIssue>> {
        let mut issues = Vec::new();

        if self.schema_version != MANIFEST_SCHEMA_VERSION {
            issues.push(ManifestIssue::new(
                "schema_version",
                format!("expected {MANIFEST_SCHEMA_VERSION}, got {}", self.schema_version),
            ));
        }
        if !valid_identifier(&self.experiment_id) {
            issues.push(ManifestIssue::new("experiment_id", "invalid or empty experiment identifier"));
        }

        if self.arms.is_empty() {
            issues.push(ManifestIssue::new("arms_empty", "at least one arm is required"));
        }
        if self.scenarios.is_empty() {
            issues.push(ManifestIssue::new("scenarios_empty", "at least one scenario is required"));
        }
        if self.horizons.is_empty() {
            issues.push(ManifestIssue::new("horizons_empty", "at least one horizon is required"));
        }
        if self.alphas.is_empty() {
            issues.push(ManifestIssue::new("alphas_empty", "at least one alpha is required"));
        }
        if self.cells.is_empty() {
            issues.push(ManifestIssue::new("cells_empty", "the frozen comparison grid is empty"));
        }

        let mut arm_ids = HashSet::new();
        let mut guarantee_classes = HashSet::new();
        for arm in &self.arms {
            guarantee_classes.insert(arm.guarantee_class);
            if !valid_identifier(&arm.arm_id) || !arm_ids.insert(arm.arm_id.as_str()) {
                issues.push(ManifestIssue::new("arm_id", format!("invalid or duplicate arm ID: {}", arm.arm_id)));
            }
            if !valid_identifier(&arm.method_family) {
                issues.push(ManifestIssue::new("method_family", format!("invalid method family for {}", arm.arm_id)));
            }
            if !valid_git_sha(&arm.commit_sha) {
                issues.push(ManifestIssue::new("commit_sha", format!("invalid code commit SHA for {}", arm.arm_id)));
            }
            if !valid_sha256(&arm.dependency_lock_sha256) {
                issues.push(ManifestIssue::new(
                    "dependency_lock_sha256",
                    format!("invalid dependency lockfile digest for {}", arm.arm_id),
                ));
            }
            if !valid_sha256(&arm.runtime_environment_sha256) {
                issues.push(ManifestIssue::new(
                    "runtime_environment_sha256",
                    format!("invalid runtime environment digest for {}", arm.arm_id),
                ));
            }
            if !valid_sha256(&arm.policy_sha256) {
                issues.push(ManifestIssue::new(
                    "policy_sha256",
                    format!("invalid policy digest for {}", arm.arm_id),
                ));
            }
            if !valid_sha256(&arm.configuration_sha256) {
                issues.push(ManifestIssue::new("configuration_sha256", format!("invalid configuration digest for {}", arm.arm_id)));
            }
        }

        if guarantee_classes.len() > 1 {
            issues.push(ManifestIssue::new(
                "mixed_guarantee_classes",
                "one manifest must compare one shared error-control objective; split FWER/FDR/SupFDR/EOP/ARL0/fixed-horizon tables",
            ));
        }

        let mut scenario_ids = HashSet::new();
        for scenario in &self.scenarios {
            if !valid_identifier(&scenario.scenario_id)
                || !scenario_ids.insert(scenario.scenario_id.as_str())
            {
                issues.push(ManifestIssue::new(
                    "scenario_id",
                    format!("invalid or duplicate scenario ID: {}", scenario.scenario_id),
                ));
            }
            if !valid_sha256(&scenario.generator_sha256) {
                issues.push(ManifestIssue::new(
                    "generator_sha256",
                    format!("invalid generator digest for {}", scenario.scenario_id),
                ));
            }
            if !valid_sha256(&scenario.scenario_config_sha256) {
                issues.push(ManifestIssue::new(
                    "scenario_config_sha256",
                    format!("invalid scenario configuration digest for {}", scenario.scenario_id),
                ));
            }
            if scenario.source_data_manifest_sha256.as_deref().is_some_and(|value| !valid_sha256(value)) {
                issues.push(ManifestIssue::new(
                    "source_data_manifest_sha256",
                    format!("invalid source data manifest digest for {}", scenario.scenario_id),
                ));
            }
        }

        let mut horizon_set = HashSet::new();
        for horizon in &self.horizons {
            if *horizon == 0 || !horizon_set.insert(*horizon) {
                issues.push(ManifestIssue::new("horizon", format!("zero or duplicate horizon: {horizon}")));
            }
        }

        let mut alpha_set = HashSet::new();
        for alpha in &self.alphas {
            if !alpha.validate() || !alpha_set.insert(alpha.clone()) {
                issues.push(ManifestIssue::new(
                    "alpha",
                    format!("invalid, non-reduced, or duplicate alpha: {}/{}", alpha.numerator, alpha.denominator),
                ));
            }
        }

        if self.stream_seed_contract.schema_version != SEED_SCHEMA_VERSION {
            issues.push(ManifestIssue::new(
                "seed_schema",
                format!("expected {SEED_SCHEMA_VERSION}"),
            ));
        }
        let expected_seed_fields = vec![
            "experiment_id".to_string(),
            "scenario_id".to_string(),
            "replicate_id".to_string(),
        ];
        if self.stream_seed_contract.key_fields != expected_seed_fields {
            issues.push(ManifestIssue::new(
                "seed_key_fields",
                "seed identity must be exactly (experiment_id, scenario_id, replicate_id) in this order",
            ));
        }
        if self.stream_seed_contract.includes_arm_identity {
            issues.push(ManifestIssue::new(
                "arm_coupled_seed",
                "algorithm arm identity must not enter the paired-stream seed",
            ));
        }

        match self.independence_unit {
            IndependenceUnit::FullHorizonReplicate => {
                if self.source_block_manifest_sha256.is_some() {
                    issues.push(ManifestIssue::new(
                        "source_block_digest",
                        "full-horizon replicate mode must not attach a source-block manifest digest",
                    ));
                }
            }
            IndependenceUnit::SourceCommonCauseBlock => {
                if !self.source_block_manifest_sha256.as_deref().is_some_and(valid_sha256) {
                    issues.push(ManifestIssue::new(
                        "source_block_digest",
                        "source/common-cause block mode requires a valid SHA-256 manifest digest",
                    ));
                }
            }
        }

        let mut observed_cells = HashSet::new();
        for cell in &self.cells {
            if !arm_ids.contains(cell.arm_id.as_str()) {
                issues.push(ManifestIssue::new("unknown_arm", format!("cell references unknown arm {}", cell.arm_id)));
            }
            if !scenario_ids.contains(cell.scenario_id.as_str()) {
                issues.push(ManifestIssue::new(
                    "unknown_scenario",
                    format!("cell references unknown scenario {}", cell.scenario_id),
                ));
            }
            if !horizon_set.contains(&cell.horizon) {
                issues.push(ManifestIssue::new(
                    "undeclared_horizon",
                    format!("cell references undeclared horizon {}", cell.horizon),
                ));
            }
            if !alpha_set.contains(&cell.alpha) {
                issues.push(ManifestIssue::new(
                    "undeclared_alpha",
                    format!("cell references undeclared alpha {}/{}", cell.alpha.numerator, cell.alpha.denominator),
                ));
            }
            if cell.replicates == 0 {
                issues.push(ManifestIssue::new("replicates_zero", "cell replicate count must be positive"));
            }

            let identity = (
                cell.arm_id.as_str(),
                cell.scenario_id.as_str(),
                cell.horizon,
                cell.alpha.clone(),
            );
            if !observed_cells.insert(identity) {
                issues.push(ManifestIssue::new("duplicate_cell", "duplicate arm/scenario/horizon/alpha cell"));
            }

            if self.execution_tier == ExecutionTier::Confirmatory {
                let min_replicates = match self.scenarios.iter().find(|s| s.scenario_id == cell.scenario_id).map(|s| s.kind) {
                    Some(ScenarioKind::Null) => 10_000,
                    Some(ScenarioKind::Alternative) => 5_000,
                    Some(ScenarioKind::NegativeControl) => 1,
                    None => 1,
                };
                if cell.replicates < min_replicates {
                    issues.push(ManifestIssue::new(
                        "confirmatory_replicates",
                        format!(
                            "cell {}/{} requires at least {min_replicates} independent units; got {}",
                            cell.arm_id, cell.scenario_id, cell.replicates
                        ),
                    ));
                }
            }
        }

        let expected_count = self.arms.len()
            .checked_mul(self.scenarios.len())
            .and_then(|n| n.checked_mul(self.horizons.len()))
            .and_then(|n| n.checked_mul(self.alphas.len()));
        if let Some(expected_count) = expected_count {
            if observed_cells.len() != expected_count {
                issues.push(ManifestIssue::new(
                    "incomplete_grid",
                    format!("expected {expected_count} unique cells, found {}", observed_cells.len()),
                ));
            }
        } else {
            issues.push(ManifestIssue::new("grid_overflow", "declared Cartesian grid size overflowed usize"));
        }

        if issues.is_empty() { Ok(()) } else { Err(issues) }
    }

    /// Deterministic digest of the exact declared manifest payload. Changing
    /// array order, a code SHA, a scenario generator or any grid cell changes
    /// the digest. The digest is not a signature or proof of source authenticity.
    pub fn manifest_sha256(&self) -> Result<String, serde_json::Error> {
        let bytes = serde_json::to_vec(self)?;
        let mut hasher = Sha256::new();
        hasher.update(MANIFEST_DIGEST_DOMAIN);
        hasher.update(bytes);
        Ok(hex(&hasher.finalize()))
    }
}

/// Derive a paired stream seed using the exact C059 V1 contract.
/// Arm identity is intentionally absent; all arms with the same experiment,
/// scenario and replicate receive identical underlying stream bytes.
pub fn paired_stream_seed(
    experiment_id: &str,
    scenario_id: &str,
    replicate_id: u64,
) -> Result<[u8; 32], ManifestIssue> {
    if !valid_seed_identifier(experiment_id) {
        return Err(ManifestIssue::new("experiment_id", "invalid seed experiment identifier"));
    }
    if !valid_seed_identifier(scenario_id) {
        return Err(ManifestIssue::new("scenario_id", "invalid seed scenario identifier"));
    }

    const DOMAIN: &[u8] = b"LUMINOUS-DYNAMICS/CMAQ-059/PAIRED-STREAM-SEED/V1\0";
    let mut hasher = Sha256::new();
    hasher.update(DOMAIN);
    hasher.update((experiment_id.len() as u64).to_be_bytes());
    hasher.update(experiment_id.as_bytes());
    hasher.update((scenario_id.len() as u64).to_be_bytes());
    hasher.update(scenario_id.as_bytes());
    hasher.update(replicate_id.to_be_bytes());

    let digest = hasher.finalize();
    let mut seed = [0_u8; 32];
    seed.copy_from_slice(&digest);
    Ok(seed)
}

pub fn paired_stream_seed_hex(
    experiment_id: &str,
    scenario_id: &str,
    replicate_id: u64,
) -> Result<String, ManifestIssue> {
    paired_stream_seed(experiment_id, scenario_id, replicate_id).map(|seed| hex(&seed))
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct PlannedReplicate {
    pub schema_version: String,
    pub manifest_sha256: String,
    pub experiment_id: String,
    pub execution_tier: ExecutionTier,
    pub independence_unit: IndependenceUnit,
    pub guarantee_class: GuaranteeClass,
    pub arm_id: String,
    pub method_family: String,
    pub code_commit_sha: String,
    pub dependency_lock_sha256: String,
    pub runtime_environment_sha256: String,
    pub policy_sha256: String,
    pub arm_configuration_sha256: String,
    pub scenario_id: String,
    pub scenario_kind: ScenarioKind,
    pub generator_sha256: String,
    pub scenario_config_sha256: String,
    pub source_data_manifest_sha256: Option<String>,
    pub horizon: u64,
    pub alpha: RationalAlpha,
    pub replicate_id: u64,
    /// Exact C059 V1 seed; algorithm-arm identity is absent.
    /// Present only for generated full-horizon replicates; external source blocks use their pinned block manifest.
    pub stream_seed_sha256: Option<String>,
    pub source_block_manifest_sha256: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct PlanSummary {
    pub schema_version: String,
    pub manifest_sha256: String,
    pub plan_sha256: String,
    pub planned_replicate_rows: u64,
    pub unique_independent_unit_keys: u64,
}

/// Write one deterministic JSONL row per arm/cell/independent replicate.
/// Memory use is bounded independently of the number of rows. For generated
/// streams, every arm receives the same seed for a given (experiment, scenario,
/// replicate); source-block rows instead bind the external block manifest.
pub fn write_plan_jsonl<W: std::io::Write>(
    manifest: &QualificationManifest,
    mut writer: W,
) -> Result<PlanSummary, String> {
    manifest.validate().map_err(|issues| {
        issues.into_iter().map(|issue| issue.to_string()).collect::<Vec<_>>().join("\n")
    })?;
    const PLAN_SCHEMA: &str = "CMAQ-063-RUN-PLAN-ROW-V1";
    const PLAN_SUMMARY_SCHEMA: &str = "CMAQ-063-RUN-PLAN-SUMMARY-V1";
    const PLAN_DOMAIN: &[u8] = b"LUMINOUS-DYNAMICS/CMAQ-063/RUN-PLAN/V1\0";
    const MAX_PLAN_ROWS: u64 = 50_000_000;

    let planned_replicate_rows = manifest.cells.iter().try_fold(0_u64, |total, cell| {
        total.checked_add(cell.replicates)
    }).ok_or_else(|| "run-plan row count overflow".to_string())?;
    if planned_replicate_rows > MAX_PLAN_ROWS {
        return Err(format!(
            "run plan has {planned_replicate_rows} rows; hard cap is {MAX_PLAN_ROWS}"
        ));
    }

    let manifest_sha256 = manifest.manifest_sha256()
        .map_err(|error| format!("manifest digest: {error}"))?;
    let unique_independent_unit_keys = manifest.scenarios.iter().try_fold(0_u64, |total, scenario| {
        let max_replicates = manifest.cells.iter()
            .filter(|cell| cell.scenario_id == scenario.scenario_id)
            .map(|cell| cell.replicates)
            .max()
            .unwrap_or(0);
        total.checked_add(max_replicates)
    }).ok_or_else(|| "unique independent-unit key count overflow".to_string())?;

    let mut plan_hasher = Sha256::new();
    plan_hasher.update(PLAN_DOMAIN);
    plan_hasher.update(manifest_sha256.as_bytes());

    for cell in &manifest.cells {
        let arm = manifest.arms.iter()
            .find(|arm| arm.arm_id == cell.arm_id)
            .ok_or_else(|| format!("unknown arm in validated cell: {}", cell.arm_id))?;
        let scenario = manifest.scenarios.iter()
            .find(|scenario| scenario.scenario_id == cell.scenario_id)
            .ok_or_else(|| format!("unknown scenario in validated cell: {}", cell.scenario_id))?;

        for replicate_id in 0..cell.replicates {
            let stream_seed_sha256 = match manifest.independence_unit {
                IndependenceUnit::FullHorizonReplicate => Some(paired_stream_seed_hex(
                    &manifest.experiment_id,
                    &scenario.scenario_id,
                    replicate_id,
                ).map_err(|error| error.to_string())?),
                IndependenceUnit::SourceCommonCauseBlock => None,
            };
            let row = PlannedReplicate {
                schema_version: PLAN_SCHEMA.to_string(),
                manifest_sha256: manifest_sha256.clone(),
                experiment_id: manifest.experiment_id.clone(),
                execution_tier: manifest.execution_tier,
                independence_unit: manifest.independence_unit,
                guarantee_class: arm.guarantee_class,
                arm_id: arm.arm_id.clone(),
                method_family: arm.method_family.clone(),
                code_commit_sha: arm.commit_sha.clone(),
                dependency_lock_sha256: arm.dependency_lock_sha256.clone(),
                runtime_environment_sha256: arm.runtime_environment_sha256.clone(),
                policy_sha256: arm.policy_sha256.clone(),
                arm_configuration_sha256: arm.configuration_sha256.clone(),
                scenario_id: scenario.scenario_id.clone(),
                scenario_kind: scenario.kind,
                generator_sha256: scenario.generator_sha256.clone(),
                scenario_config_sha256: scenario.scenario_config_sha256.clone(),
                source_data_manifest_sha256: scenario.source_data_manifest_sha256.clone(),
                horizon: cell.horizon,
                alpha: cell.alpha.clone(),
                replicate_id,
                stream_seed_sha256,
                source_block_manifest_sha256: manifest.source_block_manifest_sha256.clone(),
            };
            let row_bytes = serde_json::to_vec(&row)
                .map_err(|error| format!("plan row serialization: {error}"))?;
            plan_hasher.update((row_bytes.len() as u64).to_be_bytes());
            plan_hasher.update(&row_bytes);
            writer.write_all(&row_bytes)
                .map_err(|error| format!("write run-plan row: {error}"))?;
            writer.write_all(b"\n")
                .map_err(|error| format!("write run-plan newline: {error}"))?;
        }
    }
    writer.flush().map_err(|error| format!("flush run plan: {error}"))?;

    Ok(PlanSummary {
        schema_version: PLAN_SUMMARY_SCHEMA.to_string(),
        manifest_sha256,
        plan_sha256: hex(&plan_hasher.finalize()),
        planned_replicate_rows,
        unique_independent_unit_keys,
    })
}

pub fn parse_and_validate(json: &str) -> Result<QualificationManifest, String> {
    let manifest: QualificationManifest =
        serde_json::from_str(json).map_err(|error| format!("manifest JSON: {error}"))?;
    manifest.validate().map_err(|issues| {
        issues.into_iter().map(|issue| issue.to_string()).collect::<Vec<_>>().join("\n")
    })?;
    Ok(manifest)
}

fn valid_seed_identifier(value: &str) -> bool {
    // Match C059's V1 seed API: non-whitespace content and at most 512 UTF-8 bytes.
    !value.trim().is_empty() && value.len() <= 512
}

fn valid_identifier(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.')
        })
}

fn valid_git_sha(value: &str) -> bool {
    (value.len() == 40 || value.len() == 64)
        && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    a
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        output.push(DIGITS[(byte >> 4) as usize] as char);
        output.push(DIGITS[(byte & 0x0f) as usize] as char);
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    fn smoke_manifest() -> QualificationManifest {
        QualificationManifest {
            schema_version: MANIFEST_SCHEMA_VERSION.into(),
            experiment_id: "cmaq063-smoke".into(),
            execution_tier: ExecutionTier::Smoke,
            independence_unit: IndependenceUnit::FullHorizonReplicate,
            arms: vec![ArmDeclaration {
                arm_id: "c058".into(),
                method_family: "CMAQ-058".into(),
                guarantee_class: GuaranteeClass::AnytimeFwer,
                commit_sha: "a".repeat(40),
                dependency_lock_sha256: "c".repeat(64),
                runtime_environment_sha256: "e".repeat(64),
                policy_sha256: "d".repeat(64),
                configuration_sha256: "b".repeat(64),
            }],
            scenarios: vec![ScenarioDeclaration {
                scenario_id: "equal-conditional-iid".into(),
                kind: ScenarioKind::Null,
                generator_sha256: "c".repeat(64),
                scenario_config_sha256: "e".repeat(64),
                source_data_manifest_sha256: None,
            }],
            horizons: vec![128],
            alphas: vec![RationalAlpha { numerator: 1, denominator: 20 }],
            cells: vec![QualificationCell {
                arm_id: "c058".into(),
                scenario_id: "equal-conditional-iid".into(),
                horizon: 128,
                alpha: RationalAlpha { numerator: 1, denominator: 20 },
                replicates: 16,
            }],
            stream_seed_contract: StreamSeedContract {
                schema_version: SEED_SCHEMA_VERSION.into(),
                key_fields: vec![
                    "experiment_id".into(),
                    "scenario_id".into(),
                    "replicate_id".into(),
                ],
                includes_arm_identity: false,
            },
            source_block_manifest_sha256: None,
        }
    }

    #[test]
    fn paired_stream_seed_matches_c059_known_answer_and_is_arm_independent() {
        let seed = paired_stream_seed_hex("cmaq063-smoke", "equal-conditional-iid", 17).unwrap();
        assert_eq!(
            seed,
            "e4d7b4df9f2e0d138388469aa46d84f7a8db56fcbc10486a0d6022a0e7f9fc3c"
        );
        assert_eq!(
            paired_stream_seed_hex("cmaq063-smoke", "equal-conditional-iid", 17).unwrap(),
            seed
        );
        assert_ne!(
            paired_stream_seed_hex("cmaq063-smoke", "equal-conditional-iid", 18).unwrap(),
            seed
        );
    }

    #[test]
    fn paired_seed_identifier_validation_matches_c059_contract() {
        assert!(paired_stream_seed(" contains spaces ", "scenario/id", 1).is_ok());
        assert!(paired_stream_seed("", "scenario", 1).is_err());
        assert!(paired_stream_seed("x".repeat(513).as_str(), "scenario", 1).is_err());
    }

    #[test]
    fn run_plan_is_deterministic_and_reports_exact_rows() {
        let manifest = smoke_manifest();
        let mut first = Vec::new();
        let summary_a = write_plan_jsonl(&manifest, &mut first).unwrap();
        let mut second = Vec::new();
        let summary_b = write_plan_jsonl(&manifest, &mut second).unwrap();
        assert_eq!(first, second);
        assert_eq!(summary_a, summary_b);
        assert_eq!(summary_a.planned_replicate_rows, 16);
        assert_eq!(summary_a.unique_independent_unit_keys, 16);
        assert_eq!(first.split(|byte| *byte == b'\\n').filter(|row| !row.is_empty()).count(), 16);
    }

    #[test]
    fn source_block_run_plan_does_not_invent_prng_seeds() {
        let mut manifest = smoke_manifest();
        manifest.independence_unit = IndependenceUnit::SourceCommonCauseBlock;
        manifest.source_block_manifest_sha256 = Some("d".repeat(64));
        let mut output = Vec::new();
        let summary = write_plan_jsonl(&manifest, &mut output).unwrap();
        assert_eq!(summary.unique_independent_unit_keys, 16);
        let row = output.split(|byte| *byte == b'\\n')
            .find(|row| !row.is_empty())
            .unwrap();
        let plan: PlannedReplicate = serde_json::from_slice(row).unwrap();
        assert_eq!(plan.stream_seed_sha256, None);
        assert_eq!(plan.source_block_manifest_sha256, Some("d".repeat(64)));
    }

    #[test]
    fn run_plan_rejects_unbounded_replicate_expansion_before_writing() {
        let mut manifest = smoke_manifest();
        manifest.cells[0].replicates = 50_000_001;
        let mut output = Vec::new();
        let error = write_plan_jsonl(&manifest, &mut output).unwrap_err();
        assert!(error.contains("hard cap"));
        assert!(output.is_empty());
    }

    #[test]
    fn same_scenario_replicate_has_identical_seed_across_arms() {
        let mut manifest = smoke_manifest();
        manifest.arms.push(ArmDeclaration {
            arm_id: "c057".into(),
            method_family: "CMAQ-057".into(),
            guarantee_class: GuaranteeClass::AnytimeFwer,
            commit_sha: "f".repeat(40),
            dependency_lock_sha256: "1".repeat(64),
            runtime_environment_sha256: "2".repeat(64),
            policy_sha256: "3".repeat(64),
            configuration_sha256: "4".repeat(64),
        });
        let second_cell = manifest.cells[0].clone();
        manifest.cells.push(QualificationCell {
            arm_id: "c057".into(),
            ..second_cell
        });
        let mut output = Vec::new();
        let summary = write_plan_jsonl(&manifest, &mut output).unwrap();
        assert_eq!(summary.planned_replicate_rows, 32);
        assert_eq!(summary.unique_independent_unit_keys, 16);
        let rows = output.split(|byte| *byte == b'\\n')
            .filter(|row| !row.is_empty())
            .map(|row| serde_json::from_slice::<PlannedReplicate>(row).unwrap())
            .collect::<Vec<_>>();
        for replicate in 0..16u64 {
            assert_eq!(rows[replicate as usize].replicate_id, replicate);
            assert_eq!(rows[(replicate + 16) as usize].replicate_id, replicate);
            assert_eq!(
                rows[replicate as usize].stream_seed_sha256,
                rows[(replicate + 16) as usize].stream_seed_sha256
            );
        }
    }

    #[test]
    fn valid_smoke_manifest_and_digest_are_deterministic() {
        let manifest = smoke_manifest();
        assert!(manifest.validate().is_ok());
        assert_eq!(manifest.manifest_sha256().unwrap(), manifest.manifest_sha256().unwrap());
        assert_eq!(manifest.manifest_sha256().unwrap().len(), 64);
    }

    #[test]
    fn any_preregistered_identity_change_changes_the_manifest_digest() {
        let manifest = smoke_manifest();
        let original = manifest.manifest_sha256().unwrap();

        let mut changed_code = manifest.clone();
        changed_code.arms[0].commit_sha = "e".repeat(40);
        assert_ne!(changed_code.manifest_sha256().unwrap(), original);

        let mut changed_grid = manifest.clone();
        changed_grid.horizons[0] = 256;
        assert_ne!(changed_grid.manifest_sha256().unwrap(), original);

        let mut changed_seed_contract = manifest.clone();
        changed_seed_contract.stream_seed_contract.includes_arm_identity = true;
        assert_ne!(changed_seed_contract.manifest_sha256().unwrap(), original);

        let mut changed_scenario = manifest.clone();
        changed_scenario.scenarios[0].scenario_config_sha256 = "f".repeat(64);
        assert_ne!(changed_scenario.manifest_sha256().unwrap(), original);

        let mut changed_runtime = manifest.clone();
        changed_runtime.arms[0].runtime_environment_sha256 = "1".repeat(64);
        assert_ne!(changed_runtime.manifest_sha256().unwrap(), original);
    }

    #[test]
    fn mixed_error_control_objectives_are_rejected_from_one_leaderboard() {
        let mut manifest = smoke_manifest();
        manifest.arms.push(ArmDeclaration {
            arm_id: "scpt-fdr".into(),
            method_family: "SCPT".into(),
            guarantee_class: GuaranteeClass::Fdr,
            commit_sha: "f".repeat(40),
            dependency_lock_sha256: "1".repeat(64),
            runtime_environment_sha256: "2".repeat(64),
            policy_sha256: "3".repeat(64),
            configuration_sha256: "4".repeat(64),
        });
        // Supply the corresponding complete grid cell so the only intended
        // failure is the mixed guarantee-class declaration.
        manifest.cells.push(QualificationCell {
            arm_id: "scpt-fdr".into(),
            scenario_id: "equal-conditional-iid".into(),
            horizon: 128,
            alpha: RationalAlpha { numerator: 1, denominator: 20 },
            replicates: 16,
        });
        let errors = manifest.validate().unwrap_err();
        assert!(errors.iter().any(|error| error.code == "mixed_guarantee_classes"));
    }

    #[test]
    fn guarantee_class_is_bound_into_manifest_identity() {
        let manifest = smoke_manifest();
        let original = manifest.manifest_sha256().unwrap();
        let mut changed = manifest.clone();
        changed.arms[0].guarantee_class = GuaranteeClass::Arl0Qcd;
        assert_ne!(changed.manifest_sha256().unwrap(), original);
    }

    #[test]
    fn dependency_policy_and_scenario_config_digests_are_required() {
        let mut manifest = smoke_manifest();
        manifest.arms[0].dependency_lock_sha256 = "not-a-digest".into();
        manifest.arms[0].policy_sha256.clear();
        manifest.scenarios[0].scenario_config_sha256 = "also-not-a-digest".into();
        let errors = manifest.validate().unwrap_err();
        assert!(errors.iter().any(|error| error.code == "dependency_lock_sha256"));
        assert!(errors.iter().any(|error| error.code == "runtime_environment_sha256"));
        assert!(errors.iter().any(|error| error.code == "policy_sha256"));
        assert!(errors.iter().any(|error| error.code == "scenario_config_sha256"));
    }

    #[test]
    fn invalid_external_source_manifest_digest_is_rejected() {
        let mut manifest = smoke_manifest();
        manifest.scenarios[0].source_data_manifest_sha256 = Some("bad".into());
        let errors = manifest.validate().unwrap_err();
        assert!(errors.iter().any(|error| error.code == "source_data_manifest_sha256"));
    }

    #[test]
    fn arm_coupled_seed_is_rejected() {
        let mut manifest = smoke_manifest();
        manifest.stream_seed_contract.includes_arm_identity = true;
        let errors = manifest.validate().unwrap_err();
        assert!(errors.iter().any(|error| error.code == "arm_coupled_seed"));
    }

    #[test]
    fn missing_grid_cell_is_rejected() {
        let mut manifest = smoke_manifest();
        manifest.horizons.push(256);
        let errors = manifest.validate().unwrap_err();
        assert!(errors.iter().any(|error| error.code == "incomplete_grid"));
    }

    #[test]
    fn duplicate_cell_is_rejected() {
        let mut manifest = smoke_manifest();
        manifest.cells.push(manifest.cells[0].clone());
        let errors = manifest.validate().unwrap_err();
        assert!(errors.iter().any(|error| error.code == "duplicate_cell"));
    }

    #[test]
    fn confirmatory_null_and_alternative_counts_are_distinct() {
        let mut manifest = smoke_manifest();
        manifest.execution_tier = ExecutionTier::Confirmatory;
        let errors = manifest.validate().unwrap_err();
        assert!(errors.iter().any(|error| error.code == "confirmatory_replicates"));
        manifest.cells[0].replicates = 10_000;
        assert!(manifest.validate().is_ok());
    }

    #[test]
    fn source_block_mode_requires_a_block_manifest_digest() {
        let mut manifest = smoke_manifest();
        manifest.independence_unit = IndependenceUnit::SourceCommonCauseBlock;
        let errors = manifest.validate().unwrap_err();
        assert!(errors.iter().any(|error| error.code == "source_block_digest"));
        manifest.source_block_manifest_sha256 = Some("d".repeat(64));
        assert!(manifest.validate().is_ok());
    }

    #[test]
    fn non_reduced_or_invalid_alpha_is_rejected() {
        let mut manifest = smoke_manifest();
        manifest.alphas[0] = RationalAlpha { numerator: 2, denominator: 40 };
        manifest.cells[0].alpha = manifest.alphas[0].clone();
        let errors = manifest.validate().unwrap_err();
        assert!(errors.iter().any(|error| error.code == "alpha"));
    }

    #[test]
    fn unknown_fields_fail_during_json_deserialization() {
        let mut value = serde_json::to_value(smoke_manifest()).unwrap();
        value.as_object_mut().unwrap().insert(
            "unexpected".into(),
            serde_json::Value::Bool(true),
        );
        let json = serde_json::to_string(&value).unwrap();
        let error = parse_and_validate(&json).unwrap_err();
        assert!(error.contains("unknown field"));
    }
}
