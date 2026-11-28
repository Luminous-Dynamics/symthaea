#![forbid(unsafe_code)]

//! Frozen, fail-closed experiment manifests for the CMAQ qualification track.
//!
//! The manifest identity is the SHA-256 digest of the exact serialized struct
//! payload. Array order is therefore part of the preregistration identity.
//! This crate validates the declared grid and provenance contract; it does not
//! establish statistical validity of any monitor or generated stream.

use std::collections::{HashMap, HashSet};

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

/// Observation acquisition policy declared by an arm.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum AcquisitionMode {
    #[default]
    FullStream,
    FixedSchedule,
    AdaptiveSampling,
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
    #[serde(default)]
    pub acquisition_mode: AcquisitionMode,
    pub commit_sha: String,
    /// Dependency lockfile digest for the exact compiled method source.
    pub dependency_lock_sha256: String,
    /// Runtime image, toolchain and platform identity (e.g. a Nix flake or OCI digest).
    pub runtime_environment_sha256: String,
    /// Preregistered instrumentation, timing and energy-measurement configuration digest.
    pub resource_measurement_config_sha256: String,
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
        for arm in &self.arms {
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
            if !valid_sha256(&arm.resource_measurement_config_sha256) {
                issues.push(ManifestIssue::new(
                    "resource_measurement_config_sha256",
                    format!("invalid resource measurement configuration digest for {}", arm.arm_id),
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

        let guarantee_classes = self.arms.iter()
            .map(|arm| arm.guarantee_class)
            .collect::<HashSet<_>>();
        if guarantee_classes.len() > 1 {
            issues.push(ManifestIssue::new(
                "mixed_guarantee_classes",
                "one qualification manifest must contain only one error-control guarantee class",
            ));
        }

        let mut scenario_ids = HashSet::new();
        for scenario in &self.scenarios {
            if self.independence_unit == IndependenceUnit::SourceCommonCauseBlock
                && scenario.source_data_manifest_sha256.is_none()
            {
                issues.push(ManifestIssue::new(
                    "source_data_manifest_required",
                    format!(
                        "source/common-cause scenario {} must pin an external data/source manifest",
                        scenario.scenario_id
                    ),
                ));
            }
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
        let mut paired_replicate_counts: HashMap<(String, u64), u64> =
            HashMap::new();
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
            let paired_key = (cell.scenario_id.clone(), cell.horizon);
            if let Some(previous) = paired_replicate_counts.get(&paired_key) {
                if *previous != cell.replicates {
                    issues.push(ManifestIssue::new(
                        "unmatched_replicate_counts",
                        format!(
                            "all arms and alpha levels for scenario/horizon {}/{} require identical replicate counts ({} vs {})",
                            cell.scenario_id,
                            cell.horizon,
                            previous,
                            cell.replicates,
                        ),
                    ));
                }
            } else {
                paired_replicate_counts.insert(paired_key, cell.replicates);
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
    pub acquisition_mode: AcquisitionMode,
    pub arm_id: String,
    pub method_family: String,
    pub code_commit_sha: String,
    pub dependency_lock_sha256: String,
    pub runtime_environment_sha256: String,
    pub resource_measurement_config_sha256: String,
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
    let mut independent_unit_keys = HashSet::new();
    for scenario in &manifest.scenarios {
        let max_replicates = manifest.cells.iter()
            .filter(|cell| cell.scenario_id == scenario.scenario_id)
            .map(|cell| cell.replicates)
            .max()
            .unwrap_or(0);
        for replicate_id in 0..max_replicates {
            let key = match manifest.independence_unit {
                IndependenceUnit::FullHorizonReplicate => (
                    format!("generated:{}", scenario.scenario_id),
                    "generated-replicate".to_string(),
                    replicate_id,
                ),
                IndependenceUnit::SourceCommonCauseBlock => (
                    scenario.source_data_manifest_sha256.clone().unwrap_or_default(),
                    manifest.source_block_manifest_sha256.clone().unwrap_or_default(),
                    replicate_id,
                ),
            };
            independent_unit_keys.insert(key);
        }
    }
    let unique_independent_unit_keys = independent_unit_keys.len() as u64;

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
                acquisition_mode: arm.acquisition_mode,
                arm_id: arm.arm_id.clone(),
                method_family: arm.method_family.clone(),
                code_commit_sha: arm.commit_sha.clone(),
                dependency_lock_sha256: arm.dependency_lock_sha256.clone(),
                runtime_environment_sha256: arm.runtime_environment_sha256.clone(),
                resource_measurement_config_sha256: arm.resource_measurement_config_sha256.clone(),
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

/// Actual monitor execution provenance. One receipt is required for every
/// preregistered arm/cell/replicate in the frozen run plan.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionEndReason {
    HorizonComplete,
    AlarmStopped,
    ResourceBudgetStopped,
    AcquisitionUnavailable,
    PolicyQuarantined,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum EnergyMeterMethod {
    CpuRapl,
    GpuNvml,
    ExternalPowerMeter,
    EstimatedModel,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ResourceWorkCounter {
    pub name: String,
    pub unit: String,
    pub value: u64,
}

/// Actual per-replicate resource telemetry. Missing metrics remain None and
/// must never be silently interpreted as measured zero.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ResourceReceipt {
    pub schema_version: String,
    pub setup_wall_ns: u64,
    pub warmup_wall_ns: u64,
    pub live_wall_ns: u64,
    pub teardown_wall_ns: u64,
    pub cpu_time_ns: Option<u64>,
    pub peak_memory_bytes: Option<u64>,
    pub bytes_ingested: Option<u64>,
    pub bytes_transmitted: Option<u64>,
    pub sensor_observations: Option<u64>,
    pub sensor_wakeups: Option<u64>,
    pub host_energy_microjoules: Option<u64>,
    pub host_energy_method: Option<EnergyMeterMethod>,
    pub sensor_energy_microjoules: Option<u64>,
    pub sensor_energy_method: Option<EnergyMeterMethod>,
    pub work_counters: Vec<ResourceWorkCounter>,
}

pub const RESOURCE_RECEIPT_SCHEMA_VERSION: &str = "CMAQ-063-RESOURCE-RECEIPT-V1";

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ExecutionReceipt {
    pub schema_version: String,
    pub manifest_sha256: String,
    pub plan_sha256: String,
    pub experiment_id: String,
    pub arm_id: String,
    pub guarantee_class: GuaranteeClass,
    pub acquisition_mode: AcquisitionMode,
    pub code_commit_sha: String,
    pub dependency_lock_sha256: String,
    pub runtime_environment_sha256: String,
    pub resource_measurement_config_sha256: String,
    pub policy_sha256: String,
    pub arm_configuration_sha256: String,
    pub scenario_id: String,
    pub generator_sha256: String,
    pub scenario_config_sha256: String,
    pub source_data_manifest_sha256: Option<String>,
    pub source_block_manifest_sha256: Option<String>,
    pub horizon: u64,
    pub alpha: RationalAlpha,
    pub replicate_id: u64,
    /// "replicate-{id}" for generated full-horizon trials; externally sourced
    /// block identity for source/common-cause-block trials.
    pub independence_unit_id: String,
    /// Required for generated streams; absent for source-block replay.
    pub seed_sha256: Option<String>,
    /// Digest of the complete common source stream before arm-specific sampling or early stopping.
    pub source_stream_sha256: String,
    /// Digest of the exact observations actually consumed by this monitor.
    pub observed_data_sha256: String,
    /// Required for fixed/adaptive acquisition, absent for full-stream acquisition.
    pub acquisition_trace_sha256: Option<String>,
    /// Number of observations actually consumed by the monitor.
    pub observations_processed: u64,
    /// Setup, warm-up, live and teardown resource telemetry for this exact run.
    pub resources: ResourceReceipt,
    pub end_reason: ExecutionEndReason,
    /// First alarm/declaration sequence, inclusive. A run may continue after it.
    pub first_alarm_sequence: Option<u64>,
    /// Digest of the complete monitor/evidence trace for this replicate.
    pub output_trace_sha256: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct ResourceDistribution {
    pub measured_count: u64,
    pub missing_count: u64,
    pub p50: Option<u64>,
    pub p95: Option<u64>,
    pub p99: Option<u64>,
    pub max: Option<u64>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct EnergyMethodDistribution {
    pub method: EnergyMeterMethod,
    pub values: ResourceDistribution,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct NamedWorkCounterDistribution {
    pub name: String,
    pub unit: String,
    pub values: ResourceDistribution,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct ResourceArmSummary {
    pub arm_id: String,
    pub execution_count: u64,
    pub total_wall_ns: ResourceDistribution,
    pub live_wall_ns: ResourceDistribution,
    pub cpu_time_ns: ResourceDistribution,
    pub peak_memory_bytes: ResourceDistribution,
    pub bytes_ingested: ResourceDistribution,
    pub bytes_transmitted: ResourceDistribution,
    pub sensor_observations: ResourceDistribution,
    pub sensor_wakeups: ResourceDistribution,
    pub host_energy_by_method: Vec<EnergyMethodDistribution>,
    pub sensor_energy_by_method: Vec<EnergyMethodDistribution>,
    pub work_counters: Vec<NamedWorkCounterDistribution>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct ResourceSummary {
    pub schema_version: String,
    pub manifest_sha256: String,
    pub plan_sha256: String,
    pub arms: Vec<ResourceArmSummary>,
}

pub const RESOURCE_SUMMARY_SCHEMA_VERSION: &str = "CMAQ-063-RESOURCE-SUMMARY-V1";

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct ExecutionReceiptSummary {
    pub schema_version: String,
    pub manifest_sha256: String,
    pub plan_sha256: String,
    pub execution_receipt_count: u64,
    pub paired_source_stream_count: u64,
    pub independent_unit_count: u64,
    pub resources: ResourceSummary,
}

pub const EXECUTION_RECEIPT_SCHEMA_VERSION: &str = "CMAQ-063-EXECUTION-RECEIPT-V1";
pub const EXECUTION_RECEIPT_SUMMARY_SCHEMA_VERSION: &str =
    "CMAQ-063-EXECUTION-RECEIPT-SUMMARY-V1";
pub const MAX_EXECUTION_RECEIPTS: u64 = 5_000_000;

/// Read JSONL execution receipts with a strict row schema and hard row cap.
pub fn read_execution_receipts_jsonl<R: std::io::BufRead>(
    reader: R,
) -> Result<Vec<ExecutionReceipt>, String> {
    let mut receipts = Vec::new();
    for (line_index, line) in reader.lines().enumerate() {
        let line = line.map_err(|error| format!("read receipt line {}: {error}", line_index + 1))?;
        if line.trim().is_empty() {
            return Err(format!("blank execution receipt line {}", line_index + 1));
        }
        if receipts.len() as u64 >= MAX_EXECUTION_RECEIPTS {
            return Err(format!(
                "execution receipt stream exceeds hard cap of {} rows",
                MAX_EXECUTION_RECEIPTS
            ));
        }
        let receipt = serde_json::from_str::<ExecutionReceipt>(&line)
            .map_err(|error| format!("execution receipt line {}: {error}", line_index + 1))?;
        receipts.push(receipt);
    }
    Ok(receipts)
}

/// Reconcile actual run receipts against the exact manifest and deterministic
/// run plan. This rejects missing/duplicate executions, code/runtime/config
/// drift, arm-dependent seed derivation, and any cross-arm input-byte mismatch.
///
/// The run-plan digest is recomputed through a streaming sink; the receipts
/// are retained only up to a fixed cap. This v1 verifier is bounded, but not
/// yet an external-sort streaming verifier for multi-tens-of-millions of rows.
fn validate_resource_receipt(
    resource: &ResourceReceipt,
    acquisition_mode: AcquisitionMode,
) -> Vec<ManifestIssue> {
    let mut issues = Vec::new();
    if resource.schema_version != RESOURCE_RECEIPT_SCHEMA_VERSION {
        issues.push(ManifestIssue::new("resource_schema", "unexpected resource receipt schema"));
    }
    let total_wall_ns = resource.setup_wall_ns
        .checked_add(resource.warmup_wall_ns)
        .and_then(|total| total.checked_add(resource.live_wall_ns))
        .and_then(|total| total.checked_add(resource.teardown_wall_ns));
    if total_wall_ns.is_none_or(|total| total == 0) {
        issues.push(ManifestIssue::new(
            "resource_wall_time",
            "resource wall-time phases must have a nonzero, non-overflowing total",
        ));
    }
    if resource.host_energy_microjoules.is_some() != resource.host_energy_method.is_some() {
        issues.push(ManifestIssue::new(
            "host_energy_provenance",
            "host energy value and measurement method must either both be present or both be absent",
        ));
    }
    if resource.sensor_energy_microjoules.is_some() != resource.sensor_energy_method.is_some() {
        issues.push(ManifestIssue::new(
            "sensor_energy_provenance",
            "sensor energy value and measurement method must either both be present or both be absent",
        ));
    }
    if arm_mode_requires_trace(acquisition_mode)
        && (resource.sensor_observations.is_none() || resource.sensor_wakeups.is_none())
    {
        issues.push(ManifestIssue::new(
            "resource_acquisition_counters",
            "fixed/adaptive acquisition requires measured sensor observation and wakeup counts",
        ));
    }
    let mut counter_names = HashSet::new();
    for counter in &resource.work_counters {
        if !valid_identifier(&counter.name) || !counter_names.insert(counter.name.as_str()) {
            issues.push(ManifestIssue::new(
                "resource_work_counter_name",
                format!("invalid or duplicate work counter name: {}", counter.name),
            ));
        }
        if !valid_identifier(&counter.unit) {
            issues.push(ManifestIssue::new(
                "resource_work_counter_unit",
                format!("invalid work counter unit for {}", counter.name),
            ));
        }
    }
    issues
}

fn arm_mode_requires_trace(mode: AcquisitionMode) -> bool {
    matches!(
        mode,
        AcquisitionMode::FixedSchedule | AcquisitionMode::AdaptiveSampling
    )
}

fn nearest_rank(values: &[u64], percentile: u64) -> Option<u64> {
    if values.is_empty() {
        return None;
    }
    let rank = (percentile * values.len() as u64 + 99) / 100;
    let index = rank.saturating_sub(1).min(values.len() as u64 - 1) as usize;
    Some(values[index])
}

fn distribution(mut values: Vec<u64>, expected_count: usize) -> ResourceDistribution {
    values.sort_unstable();
    ResourceDistribution {
        measured_count: values.len() as u64,
        missing_count: expected_count.saturating_sub(values.len()) as u64,
        p50: nearest_rank(&values, 50),
        p95: nearest_rank(&values, 95),
        p99: nearest_rank(&values, 99),
        max: values.last().copied(),
    }
}

fn build_resource_summary(
    manifest: &QualificationManifest,
    manifest_sha256: &str,
    plan_sha256: &str,
    receipts: &[ExecutionReceipt],
) -> ResourceSummary {
    let mut arms = Vec::with_capacity(manifest.arms.len());
    for arm in &manifest.arms {
        let arm_receipts = receipts.iter()
            .filter(|receipt| receipt.arm_id == arm.arm_id)
            .collect::<Vec<_>>();
        let count = arm_receipts.len();
        let mut host_energy: Vec<(EnergyMeterMethod, Vec<u64>)> = Vec::new();
        let mut sensor_energy: Vec<(EnergyMeterMethod, Vec<u64>)> = Vec::new();
        let mut work: HashMap<(String, String), Vec<u64>> = HashMap::new();

        let mut total_wall = Vec::with_capacity(count);
        let mut live_wall = Vec::with_capacity(count);
        let mut cpu_time = Vec::with_capacity(count);
        let mut peak_memory = Vec::with_capacity(count);
        let mut bytes_in = Vec::with_capacity(count);
        let mut bytes_out = Vec::with_capacity(count);
        let mut sensor_observations = Vec::with_capacity(count);
        let mut sensor_wakeups = Vec::with_capacity(count);

        for receipt in &arm_receipts {
            let resource = &receipt.resources;
            if let Some(total) = resource.setup_wall_ns
                .checked_add(resource.warmup_wall_ns)
                .and_then(|total| total.checked_add(resource.live_wall_ns))
                .and_then(|total| total.checked_add(resource.teardown_wall_ns))
            {
                total_wall.push(total);
            }
            live_wall.push(resource.live_wall_ns);
            if let Some(value) = resource.cpu_time_ns { cpu_time.push(value); }
            if let Some(value) = resource.peak_memory_bytes { peak_memory.push(value); }
            if let Some(value) = resource.bytes_ingested { bytes_in.push(value); }
            if let Some(value) = resource.bytes_transmitted { bytes_out.push(value); }
            if let Some(value) = resource.sensor_observations { sensor_observations.push(value); }
            if let Some(value) = resource.sensor_wakeups { sensor_wakeups.push(value); }

            if let (Some(value), Some(method)) =
                (resource.host_energy_microjoules, resource.host_energy_method)
            {
                if let Some((_, values)) = host_energy.iter_mut().find(|(known, _)| *known == method) {
                    values.push(value);
                } else {
                    host_energy.push((method, vec![value]));
                }
            }
            if let (Some(value), Some(method)) =
                (resource.sensor_energy_microjoules, resource.sensor_energy_method)
            {
                if let Some((_, values)) = sensor_energy.iter_mut().find(|(known, _)| *known == method) {
                    values.push(value);
                } else {
                    sensor_energy.push((method, vec![value]));
                }
            }
            for counter in &resource.work_counters {
                work.entry((counter.name.clone(), counter.unit.clone()))
                    .or_default()
                    .push(counter.value);
            }
        }

        host_energy.sort_by_key(|(method, _)| *method as u8);
        sensor_energy.sort_by_key(|(method, _)| *method as u8);
        let work_counters = {
            let mut entries = work.into_iter().collect::<Vec<_>>();
            entries.sort_by(|left, right| left.0.cmp(&right.0));
            entries.into_iter().map(|((name, unit), values)| {
                NamedWorkCounterDistribution {
                    name,
                    unit,
                    values: distribution(values, count),
                }
            }).collect()
        };

        arms.push(ResourceArmSummary {
            arm_id: arm.arm_id.clone(),
            execution_count: count as u64,
            total_wall_ns: distribution(total_wall, count),
            live_wall_ns: distribution(live_wall, count),
            cpu_time_ns: distribution(cpu_time, count),
            peak_memory_bytes: distribution(peak_memory, count),
            bytes_ingested: distribution(bytes_in, count),
            bytes_transmitted: distribution(bytes_out, count),
            sensor_observations: distribution(sensor_observations, count),
            sensor_wakeups: distribution(sensor_wakeups, count),
            host_energy_by_method: host_energy.into_iter().map(|(method, values)| {
                EnergyMethodDistribution { method, values: distribution(values, count) }
            }).collect(),
            sensor_energy_by_method: sensor_energy.into_iter().map(|(method, values)| {
                EnergyMethodDistribution { method, values: distribution(values, count) }
            }).collect(),
            work_counters,
        });
    }

    ResourceSummary {
        schema_version: RESOURCE_SUMMARY_SCHEMA_VERSION.into(),
        manifest_sha256: manifest_sha256.to_string(),
        plan_sha256: plan_sha256.to_string(),
        arms,
    }
}

pub fn validate_execution_receipts(
    manifest: &QualificationManifest,
    plan_summary: &PlanSummary,
    receipts: &[ExecutionReceipt],
) -> Result<ExecutionReceiptSummary, Vec<ManifestIssue>> {
    let mut issues = Vec::new();
    if let Err(mut manifest_issues) = manifest.validate() {
        issues.append(&mut manifest_issues);
        return Err(issues);
    }

    if receipts.len() as u64 > MAX_EXECUTION_RECEIPTS {
        issues.push(ManifestIssue::new(
            "receipt_cap",
            format!(
                "{} receipts exceed the v1 in-memory validation cap of {}",
                receipts.len(), MAX_EXECUTION_RECEIPTS
            ),
        ));
        return Err(issues);
    }

    let expected_plan = match write_plan_jsonl(manifest, std::io::sink()) {
        Ok(summary) => summary,
        Err(error) => {
            issues.push(ManifestIssue::new("run_plan", error));
            return Err(issues);
        }
    };
    if plan_summary.schema_version != expected_plan.schema_version
        || plan_summary.manifest_sha256 != expected_plan.manifest_sha256
        || plan_summary.plan_sha256 != expected_plan.plan_sha256
        || plan_summary.planned_replicate_rows != expected_plan.planned_replicate_rows
        || plan_summary.unique_independent_unit_keys != expected_plan.unique_independent_unit_keys
    {
        issues.push(ManifestIssue::new(
            "plan_summary_mismatch",
            "supplied run-plan summary does not match the deterministic plan regenerated from the manifest",
        ));
    }
    if receipts.len() as u64 != expected_plan.planned_replicate_rows {
        issues.push(ManifestIssue::new(
            "receipt_count",
            format!(
                "expected {} execution receipts, found {}",
                expected_plan.planned_replicate_rows,
                receipts.len()
            ),
        ));
    }

    let manifest_sha256 = expected_plan.manifest_sha256.clone();
    let plan_sha256 = expected_plan.plan_sha256.clone();
    let arms = manifest.arms.iter().map(|arm| (arm.arm_id.as_str(), arm))
        .collect::<HashMap<_, _>>();
    let scenarios = manifest.scenarios.iter()
        .map(|scenario| (scenario.scenario_id.as_str(), scenario))
        .collect::<HashMap<_, _>>();
    let cells = manifest.cells.iter().map(|cell| {
        ((cell.arm_id.as_str(), cell.scenario_id.as_str(), cell.horizon, cell.alpha.clone()), cell)
    }).collect::<HashMap<_, _>>();

    let mut seen = HashSet::new();
    let mut cell_replicates: HashMap<(String, String, u64, RationalAlpha), HashSet<u64>> =
        HashMap::new();
    let mut paired_streams: HashMap<(String, u64, u64), (String, String)> = HashMap::new();
    let mut source_streams: HashMap<(String, u64), (String, String)> = HashMap::new();
    let mut independent_units: HashMap<(String, String, u64), String> = HashMap::new();
    let mut source_unit_owners: HashMap<(String, String, String), u64> = HashMap::new();

    for receipt in receipts {
        if receipt.schema_version != EXECUTION_RECEIPT_SCHEMA_VERSION {
            issues.push(ManifestIssue::new("receipt_schema", "unexpected execution receipt schema"));
        }
        if receipt.manifest_sha256 != manifest_sha256 {
            issues.push(ManifestIssue::new("receipt_manifest", "receipt is bound to a different manifest"));
        }
        if receipt.plan_sha256 != plan_sha256 {
            issues.push(ManifestIssue::new("receipt_plan", "receipt is bound to a different run plan"));
        }
        if receipt.experiment_id != manifest.experiment_id {
            issues.push(ManifestIssue::new("receipt_experiment", "receipt experiment ID does not match manifest"));
        }
        if !valid_sha256(&receipt.source_stream_sha256) {
            issues.push(ManifestIssue::new("source_stream_sha256", "invalid common source stream digest"));
        }
        if !valid_sha256(&receipt.observed_data_sha256) {
            issues.push(ManifestIssue::new("observed_data_sha256", "invalid consumed-observation digest"));
        }
        if receipt.acquisition_trace_sha256.as_deref().is_some_and(|value| !valid_sha256(value)) {
            issues.push(ManifestIssue::new("acquisition_trace_sha256", "invalid acquisition trace digest"));
        }
        if arm_mode_requires_trace(receipt.acquisition_mode) && receipt.acquisition_trace_sha256.is_none() {
            issues.push(ManifestIssue::new(
                "acquisition_trace_required",
                "fixed/adaptive acquisition requires an explicit acquisition-decision trace",
            ));
        }
        if receipt.acquisition_mode == AcquisitionMode::FullStream
            && receipt.acquisition_trace_sha256.is_some()
        {
            issues.push(ManifestIssue::new(
                "unexpected_acquisition_trace",
                "full-stream acquisition must not claim a sensor-selection trace",
            ));
        }
        if !valid_sha256(&receipt.output_trace_sha256) {
            issues.push(ManifestIssue::new("output_trace_sha256", "invalid monitor trace digest"));
        }
        issues.extend(validate_resource_receipt(&receipt.resources, receipt.acquisition_mode));

        let arm = match arms.get(receipt.arm_id.as_str()) {
            Some(arm) => *arm,
            None => {
                issues.push(ManifestIssue::new("receipt_unknown_arm", format!("unknown arm {}", receipt.arm_id)));
                continue;
            }
        };
        if receipt.guarantee_class != arm.guarantee_class
            || receipt.acquisition_mode != arm.acquisition_mode
            || receipt.code_commit_sha != arm.commit_sha
            || receipt.dependency_lock_sha256 != arm.dependency_lock_sha256
            || receipt.runtime_environment_sha256 != arm.runtime_environment_sha256
            || receipt.resource_measurement_config_sha256 != arm.resource_measurement_config_sha256
            || receipt.policy_sha256 != arm.policy_sha256
            || receipt.arm_configuration_sha256 != arm.configuration_sha256
        {
            issues.push(ManifestIssue::new(
                "receipt_arm_provenance",
                format!("actual code/lock/runtime/policy/configuration differs from manifest for arm {}", receipt.arm_id),
            ));
        }

        let scenario = match scenarios.get(receipt.scenario_id.as_str()) {
            Some(scenario) => *scenario,
            None => {
                issues.push(ManifestIssue::new(
                    "receipt_unknown_scenario",
                    format!("unknown scenario {}", receipt.scenario_id),
                ));
                continue;
            }
        };
        if receipt.generator_sha256 != scenario.generator_sha256
            || receipt.scenario_config_sha256 != scenario.scenario_config_sha256
            || receipt.source_data_manifest_sha256 != scenario.source_data_manifest_sha256
            || receipt.source_block_manifest_sha256 != manifest.source_block_manifest_sha256
        {
            issues.push(ManifestIssue::new(
                "receipt_scenario_provenance",
                format!("actual generator/config/source manifest differs for scenario {}", receipt.scenario_id),
            ));
        }

        let cell_key = (
            receipt.arm_id.as_str(),
            receipt.scenario_id.as_str(),
            receipt.horizon,
            receipt.alpha.clone(),
        );
        if !cells.contains_key(&cell_key) {
            issues.push(ManifestIssue::new(
                "receipt_undeclared_cell",
                format!("receipt references undeclared arm/scenario/horizon/alpha cell: {cell_key:?}"),
            ));
            continue;
        }

        let receipt_key = (
            receipt.arm_id.clone(),
            receipt.scenario_id.clone(),
            receipt.horizon,
            receipt.alpha.clone(),
            receipt.replicate_id,
        );
        if !seen.insert(receipt_key) {
            issues.push(ManifestIssue::new(
                "receipt_duplicate",
                "duplicate arm/scenario/horizon/alpha/replicate execution receipt",
            ));
        }
        cell_replicates.entry((
            receipt.arm_id.clone(),
            receipt.scenario_id.clone(),
            receipt.horizon,
            receipt.alpha.clone(),
        )).or_default().insert(receipt.replicate_id);

        match manifest.independence_unit {
            IndependenceUnit::FullHorizonReplicate => {
                let expected_unit = format!("replicate-{}", receipt.replicate_id);
                if receipt.independence_unit_id != expected_unit {
                    issues.push(ManifestIssue::new(
                        "receipt_independence_unit",
                        format!("expected {expected_unit} for generated replicate"),
                    ));
                }
                let expected_seed = paired_stream_seed_hex(
                    &manifest.experiment_id,
                    &receipt.scenario_id,
                    receipt.replicate_id,
                );
                match (expected_seed, receipt.seed_sha256.as_deref()) {
                    (Ok(expected), Some(actual)) if expected == actual => {}
                    _ => issues.push(ManifestIssue::new(
                        "receipt_seed",
                        "generated replicate seed does not match the C059 arm-independent seed contract",
                    )),
                }
            }
            IndependenceUnit::SourceCommonCauseBlock => {
                if !valid_identifier(&receipt.independence_unit_id) {
                    issues.push(ManifestIssue::new(
                        "receipt_independence_unit",
                        "source/common-cause block identity is invalid or empty",
                    ));
                }
                if receipt.seed_sha256.is_some() {
                    issues.push(ManifestIssue::new(
                        "receipt_source_seed",
                        "source-block replay must not invent a PRNG seed",
                    ));
                }
            }
        }

        if manifest.independence_unit == IndependenceUnit::SourceCommonCauseBlock {
            let owner_key = (
                receipt.source_data_manifest_sha256.clone().unwrap_or_default(),
                receipt.source_block_manifest_sha256.clone().unwrap_or_default(),
                receipt.independence_unit_id.clone(),
            );
            if let Some(previous_replicate) = source_unit_owners.get(&owner_key) {
                if *previous_replicate != receipt.replicate_id {
                    issues.push(ManifestIssue::new(
                        "independence_unit_alias",
                        "one source/common-cause block identity was reused for multiple replicate indices",
                    ));
                }
            } else {
                source_unit_owners.insert(owner_key, receipt.replicate_id);
            }
        }

        let stream_key = (
            receipt.scenario_id.clone(),
            receipt.horizon,
            receipt.replicate_id,
        );
        let stream_identity = (
            receipt.independence_unit_id.clone(),
            receipt.source_stream_sha256.clone(),
        );
        if let Some(previous) = paired_streams.get(&stream_key) {
            if *previous != stream_identity {
                issues.push(ManifestIssue::new(
                    "cross_arm_stream_mismatch",
                    format!(
                        "scenario/horizon/replicate {}/{}/{} did not receive identical input bytes and independent-unit identity",
                        receipt.scenario_id, receipt.horizon, receipt.replicate_id
                    ),
                ));
            }
        } else {
            paired_streams.insert(stream_key, stream_identity);
        }

        let source_key = (receipt.scenario_id.clone(), receipt.replicate_id);
        let source_identity = (
            receipt.independence_unit_id.clone(),
            receipt.source_stream_sha256.clone(),
        );
        if let Some(previous) = source_streams.get(&source_key) {
            if *previous != source_identity {
                issues.push(ManifestIssue::new(
                    "cross_horizon_source_stream_mismatch",
                    "the same scenario/replicate must retain one common source stream digest across all horizons and arms",
                ));
            }
        } else {
            source_streams.insert(source_key.clone(), source_identity);
        }

        let unit_key = match manifest.independence_unit {
            IndependenceUnit::FullHorizonReplicate => (
                format!("generated:{}", receipt.scenario_id),
                "generated-replicate".to_string(),
                receipt.replicate_id,
            ),
            IndependenceUnit::SourceCommonCauseBlock => (
                receipt.source_data_manifest_sha256.clone().unwrap_or_default(),
                receipt.source_block_manifest_sha256.clone().unwrap_or_default(),
                receipt.replicate_id,
            ),
        };
        if let Some(previous) = independent_units.get(&unit_key) {
            if previous != &receipt.independence_unit_id {
                issues.push(ManifestIssue::new(
                    "independence_unit_mismatch",
                    "the same scenario/replicate was assigned different independent-unit identities across horizons or arms",
                ));
            }
        } else {
            independent_units.insert(unit_key, receipt.independence_unit_id.clone());
        }

        if receipt.horizon == 0 || receipt.observations_processed > receipt.horizon
            || (receipt.observations_processed == 0
                && matches!(receipt.end_reason, ExecutionEndReason::HorizonComplete | ExecutionEndReason::AlarmStopped))
        {
            issues.push(ManifestIssue::new(
                "receipt_observation_count",
                "observations processed must be in 1..=horizon for completed/alarm-stopped runs, or 0..=horizon for interrupted runs",
            ));
        }
        if receipt.first_alarm_sequence.is_some_and(|sequence| {
            sequence == 0 || sequence > receipt.observations_processed
        }) {
            issues.push(ManifestIssue::new(
                "receipt_alarm_sequence",
                "first alarm must occur within the observations actually consumed",
            ));
        }
        match receipt.end_reason {
            ExecutionEndReason::HorizonComplete
                if receipt.observations_processed != receipt.horizon =>
            {
                issues.push(ManifestIssue::new(
                    "receipt_incomplete_horizon",
                    "horizon_complete requires exactly the declared number of observations",
                ));
            }
            ExecutionEndReason::AlarmStopped
                if receipt.first_alarm_sequence != Some(receipt.observations_processed) =>
            {
                issues.push(ManifestIssue::new(
                    "receipt_alarm_stop",
                    "alarm_stopped requires the first alarm to be the final consumed observation",
                ));
            }
            _ => {}
        }
    }

    for cell in &manifest.cells {
        let key = (
            cell.arm_id.clone(),
            cell.scenario_id.clone(),
            cell.horizon,
            cell.alpha.clone(),
        );
        let observed = cell_replicates.get(&key).cloned().unwrap_or_default();
        if observed.len() as u64 != cell.replicates
            || (0..cell.replicates).any(|replicate| !observed.contains(&replicate))
        {
            issues.push(ManifestIssue::new(
                "receipt_cell_coverage",
                format!(
                    "cell {}/{}/H{}/alpha {}/{} has {} receipts; expected exactly replicate IDs 0..{}",
                    cell.arm_id, cell.scenario_id, cell.horizon,
                    cell.alpha.numerator, cell.alpha.denominator,
                    observed.len(), cell.replicates
                ),
            ));
        }
    }

    if independent_units.len() as u64 != expected_plan.unique_independent_unit_keys {
        issues.push(ManifestIssue::new(
            "independent_unit_count_mismatch",
            format!(
                "receipt set contains {} independent units; plan requires {}",
                independent_units.len(),
                expected_plan.unique_independent_unit_keys
            ),
        ));
    }

    if issues.is_empty() {
        Ok(ExecutionReceiptSummary {
            schema_version: EXECUTION_RECEIPT_SUMMARY_SCHEMA_VERSION.to_string(),
            manifest_sha256,
            plan_sha256,
            execution_receipt_count: receipts.len() as u64,
            paired_source_stream_count: source_streams.len() as u64,
            independent_unit_count: independent_units.len() as u64,
            resources: build_resource_summary(
                manifest,
                &manifest_sha256,
                &plan_sha256,
                receipts,
            ),
        })
    } else {
        Err(issues)
    }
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

    fn valid_resource_receipt() -> ResourceReceipt {
        ResourceReceipt {
            schema_version: RESOURCE_RECEIPT_SCHEMA_VERSION.into(),
            setup_wall_ns: 1,
            warmup_wall_ns: 2,
            live_wall_ns: 3,
            teardown_wall_ns: 0,
            cpu_time_ns: Some(4),
            peak_memory_bytes: Some(5),
            bytes_ingested: Some(6),
            bytes_transmitted: Some(7),
            sensor_observations: Some(8),
            sensor_wakeups: Some(9),
            host_energy_microjoules: None,
            host_energy_method: None,
            sensor_energy_microjoules: None,
            sensor_energy_method: None,
            work_counters: vec![
                ResourceWorkCounter {
                    name: "feature_coordinates".into(),
                    unit: "coordinates".into(),
                    value: 128,
                },
            ],
        }
    }

    fn two_arm_manifest_with_two_replicates() -> QualificationManifest {
        let mut manifest = smoke_manifest();
        manifest.cells[0].replicates = 2;
        manifest.arms.push(ArmDeclaration {
            arm_id: "c057".into(),
            method_family: "CMAQ-057".into(),
            guarantee_class: GuaranteeClass::AnytimeFwer,
            acquisition_mode: AcquisitionMode::FullStream,
            commit_sha: "f".repeat(40),
            dependency_lock_sha256: "1".repeat(64),
            runtime_environment_sha256: "2".repeat(64),
            resource_measurement_config_sha256: "5".repeat(64),
            policy_sha256: "3".repeat(64),
            configuration_sha256: "4".repeat(64),
        });
        let second = manifest.cells[0].clone();
        manifest.cells.push(QualificationCell { arm_id: "c057".into(), ..second });
        manifest
    }

    fn execution_receipts(
        manifest: &QualificationManifest,
        plan: &PlanSummary,
    ) -> Vec<ExecutionReceipt> {
        let arm_by_id = manifest.arms.iter()
            .map(|arm| (arm.arm_id.as_str(), arm))
            .collect::<HashMap<_, _>>();
        let scenario = &manifest.scenarios[0];
        let mut receipts = Vec::new();
        for cell in &manifest.cells {
            let arm = arm_by_id[cell.arm_id.as_str()];
            for replicate_id in 0..cell.replicates {
                receipts.push(ExecutionReceipt {
                    schema_version: EXECUTION_RECEIPT_SCHEMA_VERSION.into(),
                    manifest_sha256: plan.manifest_sha256.clone(),
                    plan_sha256: plan.plan_sha256.clone(),
                    experiment_id: manifest.experiment_id.clone(),
                    arm_id: arm.arm_id.clone(),
                    guarantee_class: arm.guarantee_class,
                    acquisition_mode: arm.acquisition_mode,
                    code_commit_sha: arm.commit_sha.clone(),
                    dependency_lock_sha256: arm.dependency_lock_sha256.clone(),
                    runtime_environment_sha256: arm.runtime_environment_sha256.clone(),
                    resource_measurement_config_sha256: arm.resource_measurement_config_sha256.clone(),
                    policy_sha256: arm.policy_sha256.clone(),
                    arm_configuration_sha256: arm.configuration_sha256.clone(),
                    scenario_id: scenario.scenario_id.clone(),
                    generator_sha256: scenario.generator_sha256.clone(),
                    scenario_config_sha256: scenario.scenario_config_sha256.clone(),
                    source_data_manifest_sha256: scenario.source_data_manifest_sha256.clone(),
                    source_block_manifest_sha256: manifest.source_block_manifest_sha256.clone(),
                    horizon: cell.horizon,
                    alpha: cell.alpha.clone(),
                    replicate_id,
                    independence_unit_id: match manifest.independence_unit {
                        IndependenceUnit::FullHorizonReplicate => format!("replicate-{replicate_id}"),
                        IndependenceUnit::SourceCommonCauseBlock => format!("source-block-{replicate_id}"),
                    },
                    seed_sha256: match manifest.independence_unit {
                        IndependenceUnit::FullHorizonReplicate => Some(
                            paired_stream_seed_hex(
                                &manifest.experiment_id,
                                &scenario.scenario_id,
                                replicate_id,
                            ).unwrap()
                        ),
                        IndependenceUnit::SourceCommonCauseBlock => None,
                    },
                    source_stream_sha256: format!("{:064x}", replicate_id + 1),
                    observed_data_sha256: format!("{:064x}", replicate_id + 20),
                    acquisition_trace_sha256: match arm.acquisition_mode {
                        AcquisitionMode::FullStream => None,
                        AcquisitionMode::FixedSchedule | AcquisitionMode::AdaptiveSampling => {
                            Some(format!("{:064x}", replicate_id + 30))
                        }
                    },
                    observations_processed: cell.horizon,
                    resources: ResourceReceipt {
                        schema_version: RESOURCE_RECEIPT_SCHEMA_VERSION.into(),
                        setup_wall_ns: 100,
                        warmup_wall_ns: 200,
                        live_wall_ns: 300,
                        teardown_wall_ns: 0,
                        cpu_time_ns: Some(500),
                        peak_memory_bytes: Some(4096),
                        bytes_ingested: Some(1024),
                        bytes_transmitted: Some(128),
                        sensor_observations: Some(cell.horizon),
                        sensor_wakeups: Some(cell.horizon),
                        host_energy_microjoules: None,
                        host_energy_method: None,
                        sensor_energy_microjoules: None,
                        sensor_energy_method: None,
                        work_counters: vec![ResourceWorkCounter {
                            name: "evidence_updates".into(),
                            unit: "updates".into(),
                            value: cell.horizon,
                        }],
                    },
                    end_reason: ExecutionEndReason::HorizonComplete,
                    first_alarm_sequence: None,
                    output_trace_sha256: format!("{:064x}", replicate_id + 10),
                });
            }
        }
        receipts
    }

    #[test]
    fn receipt_jsonl_parser_rejects_unknown_fields_and_blank_rows() {
        let unknown = r#"{"schema_version":"x","unknown":true}"#;
        assert!(read_execution_receipts_jsonl(unknown.as_bytes()).unwrap_err().contains("unknown field"));
        assert!(read_execution_receipts_jsonl(b"\n").unwrap_err().contains("blank"));
    }

    #[test]
    fn resource_summary_uses_nearest_rank_and_keeps_energy_methods_separate() {
        let mut manifest = two_arm_manifest_with_two_replicates();
        manifest.arms[1].resource_measurement_config_sha256 = "6".repeat(64);
        let plan = write_plan_jsonl(&manifest, std::io::sink()).unwrap();
        let mut receipts = execution_receipts(&manifest, &plan);

        // Give one arm hardware-metered energy and the other explicitly estimated energy.
        receipts[0].resources.host_energy_microjoules = Some(100);
        receipts[0].resources.host_energy_method = Some(EnergyMeterMethod::CpuRapl);
        receipts[1].resources.host_energy_microjoules = Some(200);
        receipts[1].resources.host_energy_method = Some(EnergyMeterMethod::CpuRapl);
        receipts[2].resources.host_energy_microjoules = Some(900);
        receipts[2].resources.host_energy_method = Some(EnergyMeterMethod::EstimatedModel);
        receipts[3].resources.host_energy_microjoules = None;
        receipts[3].resources.host_energy_method = None;

        let summary = validate_execution_receipts(&manifest, &plan, &receipts).unwrap();
        let first = &summary.resources.arms[0];
        assert_eq!(first.total_wall_ns.p50, Some(600));
        assert_eq!(first.total_wall_ns.p99, Some(600));
        assert_eq!(first.cpu_time_ns.measured_count, 2);
        assert_eq!(first.host_energy_by_method.len(), 1);
        assert_eq!(first.host_energy_by_method[0].method, EnergyMeterMethod::CpuRapl);
        let second = &summary.resources.arms[1];
        assert_eq!(second.host_energy_by_method.len(), 1);
        assert_eq!(second.host_energy_by_method[0].method, EnergyMeterMethod::EstimatedModel);
        assert_eq!(second.host_energy_by_method[0].values.missing_count, 1);
    }

    #[test]
    fn execution_receipts_reconcile_exact_artifacts_and_paired_streams() {
        let manifest = two_arm_manifest_with_two_replicates();
        let mut plan_bytes = Vec::new();
        let plan = write_plan_jsonl(&manifest, &mut plan_bytes).unwrap();
        let receipts = execution_receipts(&manifest, &plan);
        let summary = validate_execution_receipts(&manifest, &plan, &receipts).unwrap();
        assert_eq!(summary.execution_receipt_count, 4);
        assert_eq!(summary.paired_source_stream_count, 2);
        assert_eq!(summary.independent_unit_count, 2);
    }

    #[test]
    fn source_block_execution_receipts_bind_block_manifest_without_prng_seed() {
        let mut manifest = two_arm_manifest_with_two_replicates();
        manifest.independence_unit = IndependenceUnit::SourceCommonCauseBlock;
        manifest.source_block_manifest_sha256 = Some("a".repeat(64));
        manifest.scenarios[0].source_data_manifest_sha256 = Some("b".repeat(64));
        let plan = write_plan_jsonl(&manifest, std::io::sink()).unwrap();
        let receipts = execution_receipts(&manifest, &plan);
        assert!(receipts.iter().all(|receipt| receipt.seed_sha256.is_none()));
        let summary = validate_execution_receipts(&manifest, &plan, &receipts).unwrap();
        assert_eq!(summary.independent_unit_count, 2);
    }

    #[test]
    fn one_source_block_cannot_be_counted_as_two_independent_replicates() {
        let mut manifest = two_arm_manifest_with_two_replicates();
        manifest.independence_unit = IndependenceUnit::SourceCommonCauseBlock;
        manifest.source_block_manifest_sha256 = Some("a".repeat(64));
        manifest.scenarios[0].source_data_manifest_sha256 = Some("b".repeat(64));
        let plan = write_plan_jsonl(&manifest, std::io::sink()).unwrap();
        let mut receipts = execution_receipts(&manifest, &plan);
        for receipt in receipts.iter_mut().filter(|receipt| receipt.replicate_id == 1) {
            receipt.independence_unit_id = "source-block-0".into();
        }
        let errors = validate_execution_receipts(&manifest, &plan, &receipts).unwrap_err();
        assert!(errors.iter().any(|error| error.code == "independence_unit_alias"));
    }

    #[test]
    fn receipt_with_different_source_block_manifest_is_rejected() {
        let mut manifest = two_arm_manifest_with_two_replicates();
        manifest.independence_unit = IndependenceUnit::SourceCommonCauseBlock;
        manifest.source_block_manifest_sha256 = Some("a".repeat(64));
        manifest.scenarios[0].source_data_manifest_sha256 = Some("b".repeat(64));
        let plan = write_plan_jsonl(&manifest, std::io::sink()).unwrap();
        let mut receipts = execution_receipts(&manifest, &plan);
        receipts[0].source_block_manifest_sha256 = Some("c".repeat(64));
        let errors = validate_execution_receipts(&manifest, &plan, &receipts).unwrap_err();
        assert!(errors.iter().any(|error| error.code == "receipt_scenario_provenance"));
    }

    #[test]
    fn adaptive_acquisition_requires_an_auditable_selection_trace() {
        let mut manifest = two_arm_manifest_with_two_replicates();
        manifest.arms[1].acquisition_mode = AcquisitionMode::AdaptiveSampling;
        let plan = write_plan_jsonl(&manifest, std::io::sink()).unwrap();
        let mut receipts = execution_receipts(&manifest, &plan);
        assert!(validate_execution_receipts(&manifest, &plan, &receipts).is_ok());
        receipts[2].acquisition_trace_sha256 = None;
        let errors = validate_execution_receipts(&manifest, &plan, &receipts).unwrap_err();
        assert!(errors.iter().any(|error| error.code == "acquisition_trace_required"));
    }

    #[test]
    fn adaptive_arms_may_consume_different_subsets_of_the_same_source_stream() {
        let mut manifest = two_arm_manifest_with_two_replicates();
        manifest.arms[1].acquisition_mode = AcquisitionMode::AdaptiveSampling;
        let plan = write_plan_jsonl(&manifest, std::io::sink()).unwrap();
        let mut receipts = execution_receipts(&manifest, &plan);

        // Same full source bytes, different selected observations and policy traces.
        receipts[2].observed_data_sha256 = "a".repeat(64);
        receipts[2].observations_processed = 3;
        receipts[2].end_reason = ExecutionEndReason::ResourceBudgetStopped;
        receipts[2].acquisition_trace_sha256 = Some("b".repeat(64));

        let summary = validate_execution_receipts(&manifest, &plan, &receipts).unwrap();
        assert_eq!(summary.paired_source_stream_count, 2);
    }

    #[test]
    fn execution_receipts_reject_arm_dependent_input_streams() {
        let manifest = two_arm_manifest_with_two_replicates();
        let plan = write_plan_jsonl(&manifest, std::io::sink()).unwrap();
        let mut receipts = execution_receipts(&manifest, &plan);
        receipts[2].source_stream_sha256 = "a".repeat(64);
        let errors = validate_execution_receipts(&manifest, &plan, &receipts).unwrap_err();
        assert!(errors.iter().any(|error| error.code == "cross_arm_stream_mismatch"));
    }

    #[test]
    fn execution_receipts_reject_actual_runtime_drift_and_missing_replicates() {
        let manifest = two_arm_manifest_with_two_replicates();
        let plan = write_plan_jsonl(&manifest, std::io::sink()).unwrap();
        let mut receipts = execution_receipts(&manifest, &plan);
        receipts[0].runtime_environment_sha256 = "a".repeat(64);
        receipts.pop();
        let errors = validate_execution_receipts(&manifest, &plan, &receipts).unwrap_err();
        assert!(errors.iter().any(|error| error.code == "receipt_arm_provenance"));
        assert!(errors.iter().any(|error| error.code == "receipt_count"));
        assert!(errors.iter().any(|error| error.code == "receipt_cell_coverage"));
    }

    #[test]
    fn common_source_stream_digest_must_match_across_horizons() {
        let mut manifest = smoke_manifest();
        manifest.horizons = vec![64, 128];
        manifest.cells.push(QualificationCell {
            arm_id: "c058".into(),
            scenario_id: "equal-conditional-iid".into(),
            horizon: 64,
            alpha: RationalAlpha { numerator: 1, denominator: 20 },
            replicates: 16,
        });
        let plan = write_plan_jsonl(&manifest, std::io::sink()).unwrap();
        let mut receipts = execution_receipts(&manifest, &plan);
        for receipt in receipts.iter_mut().filter(|receipt| receipt.horizon == 64) {
            receipt.source_stream_sha256 = "a".repeat(64);
        }
        let errors = validate_execution_receipts(&manifest, &plan, &receipts).unwrap_err();
        assert!(errors.iter().any(|error| error.code == "cross_horizon_source_stream_mismatch"));
    }

    #[test]
    fn acquisition_unavailable_before_first_sample_is_a_valid_interrupted_receipt() {
        let manifest = smoke_manifest();
        let plan = write_plan_jsonl(&manifest, std::io::sink()).unwrap();
        let mut receipts = execution_receipts(&manifest, &plan);
        receipts[0].observations_processed = 0;
        receipts[0].end_reason = ExecutionEndReason::AcquisitionUnavailable;
        let summary = validate_execution_receipts(&manifest, &plan, &receipts).unwrap();
        assert_eq!(summary.execution_receipt_count, 16);
    }

    #[test]
    fn execution_receipts_distinguish_first_alarm_from_termination() {
        let manifest = smoke_manifest();
        let plan = write_plan_jsonl(&manifest, std::io::sink()).unwrap();
        let mut receipts = execution_receipts(&manifest, &plan);

        // A multi-declaration monitor may continue sampling after its first alarm.
        receipts[0].first_alarm_sequence = Some(31);
        assert!(validate_execution_receipts(&manifest, &plan, &receipts).is_ok());

        // A monitor which explicitly stops at its first alarm must stop there.
        receipts[0].observations_processed = 32;
        receipts[0].end_reason = ExecutionEndReason::AlarmStopped;
        let errors = validate_execution_receipts(&manifest, &plan, &receipts).unwrap_err();
        assert!(errors.iter().any(|error| error.code == "receipt_alarm_stop"));

        // A receipt may not claim an alarm after the last observation actually consumed.
        receipts[0].end_reason = ExecutionEndReason::ResourceBudgetStopped;
        receipts[0].first_alarm_sequence = Some(33);
        let errors = validate_execution_receipts(&manifest, &plan, &receipts).unwrap_err();
        assert!(errors.iter().any(|error| error.code == "receipt_alarm_sequence"));
    }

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
                acquisition_mode: AcquisitionMode::FullStream,
                commit_sha: "a".repeat(40),
                dependency_lock_sha256: "c".repeat(64),
                runtime_environment_sha256: "e".repeat(64),
                resource_measurement_config_sha256: "f".repeat(64),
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
            acquisition_mode: AcquisitionMode::FullStream,
            commit_sha: "f".repeat(40),
            dependency_lock_sha256: "1".repeat(64),
            runtime_environment_sha256: "2".repeat(64),
            resource_measurement_config_sha256: "5".repeat(64),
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
    fn resource_receipt_rejects_energy_without_meter_provenance() {
        let mut resource = valid_resource_receipt();
        resource.host_energy_microjoules = Some(123);
        let issues = validate_resource_receipt(&resource, AcquisitionMode::FullStream);
        assert!(issues.iter().any(|issue| issue.code == "host_energy_provenance"));
    }

    #[test]
    fn resource_receipt_accepts_explicit_estimated_energy_and_keeps_it_labelled() {
        let mut resource = valid_resource_receipt();
        resource.host_energy_microjoules = Some(123);
        resource.host_energy_method = Some(EnergyMeterMethod::EstimatedModel);
        assert!(validate_resource_receipt(&resource, AcquisitionMode::FullStream).is_empty());
        assert_eq!(resource.host_energy_method, Some(EnergyMeterMethod::EstimatedModel));
    }

    #[test]
    fn resource_receipt_rejects_duplicate_work_counter_names() {
        let mut resource = valid_resource_receipt();
        resource.work_counters.push(ResourceWorkCounter {
            name: "feature_coordinates".into(),
            unit: "flops".into(),
            value: 999,
        });
        let issues = validate_resource_receipt(&resource, AcquisitionMode::FullStream);
        assert!(issues.iter().any(|issue| issue.code == "resource_work_counter_name"));
    }

    #[test]
    fn adaptive_resource_receipt_requires_sensor_observation_and_wakeup_counts() {
        let mut resource = valid_resource_receipt();
        resource.sensor_observations = None;
        resource.sensor_wakeups = None;
        let issues = validate_resource_receipt(&resource, AcquisitionMode::AdaptiveSampling);
        assert!(issues.iter().any(|issue| issue.code == "resource_acquisition_counters"));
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

        let mut changed_resource_config = manifest.clone();
        changed_resource_config.arms[0].resource_measurement_config_sha256 = "2".repeat(64);
        assert_ne!(changed_resource_config.manifest_sha256().unwrap(), original);

        let mut changed_acquisition = manifest.clone();
        changed_acquisition.arms[0].acquisition_mode = AcquisitionMode::AdaptiveSampling;
        assert_ne!(changed_acquisition.manifest_sha256().unwrap(), original);
    }

    #[test]
    fn mixed_error_control_objectives_are_rejected_from_one_leaderboard() {
        let mut manifest = smoke_manifest();
        manifest.arms.push(ArmDeclaration {
            arm_id: "scpt-fdr".into(),
            method_family: "SCPT".into(),
            guarantee_class: GuaranteeClass::Fdr,
            acquisition_mode: AcquisitionMode::FullStream,
            commit_sha: "f".repeat(40),
            dependency_lock_sha256: "1".repeat(64),
            runtime_environment_sha256: "2".repeat(64),
            resource_measurement_config_sha256: "5".repeat(64),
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
        manifest.arms[0].runtime_environment_sha256 = "not-a-runtime-digest".into();
        manifest.arms[0].resource_measurement_config_sha256 = "not-a-resource-digest".into();
        manifest.arms[0].policy_sha256.clear();
        manifest.scenarios[0].scenario_config_sha256 = "also-not-a-digest".into();
        let errors = manifest.validate().unwrap_err();
        assert!(errors.iter().any(|error| error.code == "dependency_lock_sha256"));
        assert!(errors.iter().any(|error| error.code == "runtime_environment_sha256"));
        assert!(errors.iter().any(|error| error.code == "resource_measurement_config_sha256"));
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
    fn shared_source_blocks_across_scenarios_are_not_double_counted() {
        let mut manifest = smoke_manifest();
        manifest.independence_unit = IndependenceUnit::SourceCommonCauseBlock;
        manifest.source_block_manifest_sha256 = Some("a".repeat(64));
        manifest.scenarios[0].source_data_manifest_sha256 = Some("b".repeat(64));
        manifest.scenarios.push(ScenarioDeclaration {
            scenario_id: "same-source-alternative".into(),
            kind: ScenarioKind::Alternative,
            generator_sha256: "c".repeat(64),
            scenario_config_sha256: "d".repeat(64),
            source_data_manifest_sha256: Some("b".repeat(64)),
        });
        let original_cell = manifest.cells[0].clone();
        manifest.cells.push(QualificationCell {
            scenario_id: "same-source-alternative".into(),
            ..original_cell
        });
        let plan = write_plan_jsonl(&manifest, std::io::sink()).unwrap();
        // Both scenario definitions refer to the same pinned source/block manifest
        // and replicate indices, so each physical block is counted once.
        assert_eq!(plan.unique_independent_unit_keys, 16);
    }

    #[test]
    fn source_block_mode_requires_external_source_manifest_per_scenario() {
        let mut manifest = two_arm_manifest_with_two_replicates();
        manifest.independence_unit = IndependenceUnit::SourceCommonCauseBlock;
        manifest.source_block_manifest_sha256 = Some("a".repeat(64));
        let errors = manifest.validate().unwrap_err();
        assert!(errors.iter().any(|error| error.code == "source_data_manifest_required"));
    }

    #[test]
    fn manifest_rejects_mixed_guarantee_classes() {
        let mut manifest = two_arm_manifest_with_two_replicates();
        manifest.arms[1].guarantee_class = GuaranteeClass::Fdr;
        let errors = manifest.validate().unwrap_err();
        assert!(errors.iter().any(|error| error.code == "mixed_guarantee_classes"));
    }

    #[test]
    fn manifest_rejects_unmatched_replicate_counts_across_arms() {
        let mut manifest = two_arm_manifest_with_two_replicates();
        manifest.cells[1].replicates = 3;
        let errors = manifest.validate().unwrap_err();
        assert!(errors.iter().any(|error| error.code == "unmatched_replicate_counts"));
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
