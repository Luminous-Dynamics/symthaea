// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! Typed, fail-closed access to the PsychBench pilot registry.
//!
//! The bundled registry is intentionally incomplete. It describes selected
//! anchor tasks and PCE, not the complete benchmark crate inventory. Do not use
//! its entry count to publish a total benchmark count.

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt;

pub const REGISTRY_SCHEMA_VERSION: u32 = 1;
pub const PILOT_REGISTRY_JSON: &str = include_str!("../registry/psych_bench_registry_v0.1.json");
pub const PILOT_REGISTRY_SCHEMA_JSON: &str =
    include_str!("../registry/psych_bench_registry_v0.1.schema.json");
pub const EXTENSION_REGISTRY_SCHEMA_VERSION: u32 = 1;
pub const EXTENSION_REGISTRY_JSON: &str =
    include_str!("../registry/psych_bench_extension_registry_v0.1.json");
pub const EXTENSION_REGISTRY_SCHEMA_JSON: &str =
    include_str!("../registry/psych_bench_extension_registry_v0.1.schema.json");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RegistryMaturity {
    PilotIncomplete,
    Complete,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceClass {
    SyntheticMechanism,
    ExternalTask,
    HumanNormed,
    EcologicalInteractive,
    TheoryProbe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkValidationStatus {
    MechanicsOnly,
    Unvalidated,
    ExternallyScored,
    HumanAnchored,
    CausallySupported,
    IndependentlyReplicated,
    TheoryProbeOnly,
    EnvironmentSmokeUnvalidated,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricDirection {
    Higher,
    Lower,
    Target,
    ConstructDiagnostic,
    CalibrationDiagnostic,
    DiagnosticOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricValidationStatus {
    VerifiedInCode,
    FeatureGated,
    SemanticsNeedsAudit,
    NotImplemented,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlStatus {
    NotQualified,
    Partial,
    SmokeControlsOnly,
    Qualified,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PsychBenchRegistry {
    pub registry_id: String,
    pub registry_version: String,
    pub schema_version: u32,
    pub maturity: RegistryMaturity,
    pub generated_at: String,
    pub completeness_note: String,
    pub evidence_classes: Vec<EvidenceClass>,
    pub comparison_policy: ComparisonPolicy,
    pub metric_policy: MetricPolicy,
    pub benchmarks: Vec<BenchmarkDefinition>,
}

/// Deliberately narrow inventory for newly added evaluator/scorer substrates.
/// This is separate from the eight-task pilot registry and must not be added
/// to benchmark-count reporting as though each entry were a validated task.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PsychBenchExtensionRegistry {
    pub registry_id: String,
    pub registry_version: String,
    pub schema_version: u32,
    pub maturity: RegistryMaturity,
    pub generated_at: String,
    pub completeness_note: String,
    pub extensions: Vec<PsychBenchExtensionDefinition>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExtensionKind {
    ScorerSubstrate,
    ActiveAcquisition,
    ScenarioScorer,
    ParetoEvaluator,
    DatasetAdapter,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExtensionTestExecutionStatus {
    NotExecuted,
    Passed,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PsychBenchExtensionDefinition {
    pub id: String,
    pub name: String,
    pub domain: String,
    pub kind: ExtensionKind,
    pub implementation_path: String,
    pub evidence_classes: Vec<EvidenceClass>,
    pub validation_status: BenchmarkValidationStatus,
    pub source_test_count: usize,
    pub test_execution_status: ExtensionTestExecutionStatus,
    pub metric_families: Vec<String>,
    pub dataset_adapters: Vec<String>,
    pub pending: Vec<String>,
    pub claim_eligibility: ExtensionClaimEligibility,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExtensionClaimEligibility {
    pub human_normative: bool,
    pub external_comparison: bool,
    pub sota: bool,
    pub consciousness: bool,
    pub note: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComparisonPolicy {
    pub same_protocol_inter_system: String,
    pub human_normative: String,
    pub consciousness: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricPolicy {
    pub bounds: String,
    pub missing: String,
    pub unqualified: String,
    pub aggregation: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkDefinition {
    pub id: String,
    pub version: String,
    pub benchmark_name: String,
    pub domain: String,
    pub construct_card: ConstructCard,
    pub implementation_path: String,
    pub evidence_classes: Vec<EvidenceClass>,
    pub validation_status: BenchmarkValidationStatus,
    pub stimulus_provenance: StimulusProvenance,
    pub paradigm_sources: Vec<ParadigmSource>,
    pub metrics: Vec<MetricDefinition>,
    pub controls: Controls,
    pub comparison_eligibility: ComparisonEligibility,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConstructCard {
    pub construct: String,
    pub operationalization: String,
    pub exclusions: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StimulusProvenance {
    pub kind: String,
    pub generator: String,
    pub external_dataset: Option<String>,
    pub licence: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParadigmSource {
    pub citation: String,
    pub doi: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricDefinition {
    pub id: String,
    #[serde(default)]
    pub key: Option<String>,
    #[serde(default)]
    pub key_pattern: Option<String>,
    #[serde(default)]
    pub parameters: Option<serde_json::Map<String, serde_json::Value>>,
    pub unit: String,
    pub bounds: MetricBounds,
    pub direction: MetricDirection,
    pub estimand: String,
    pub comparison_status: String,
    pub validation_status: MetricValidationStatus,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricBounds {
    pub lower: f64,
    pub upper: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Controls {
    pub status: ControlStatus,
    pub positive_controls: Vec<String>,
    pub negative_controls: Vec<String>,
    pub note: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComparisonEligibility {
    pub inter_system_same_protocol: String,
    pub human_normative: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegistryValidationError {
    pub message: String,
}

impl RegistryValidationError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for RegistryValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for RegistryValidationError {}

impl PsychBenchRegistry {
    /// Parse and validate the supplied JSON registry.
    pub fn from_json(json: &str) -> Result<Self, RegistryValidationError> {
        let registry: Self = serde_json::from_str(json)
            .map_err(|error| RegistryValidationError::new(format!("registry JSON: {error}")))?;
        registry.validate()?;
        Ok(registry)
    }

    /// Parse the bundled pilot registry and apply the same validation rules.
    pub fn pilot() -> Result<Self, RegistryValidationError> {
        Self::from_json(PILOT_REGISTRY_JSON)
    }

    /// Fail-closed structural and claim-boundary validation.
    pub fn validate(&self) -> Result<(), RegistryValidationError> {
        if self.registry_id != "org.luminousdynamics.symthaea.psychbench" {
            return Err(RegistryValidationError::new(
                "unexpected registry_id; refusing to interpret an unknown registry",
            ));
        }
        if self.schema_version != REGISTRY_SCHEMA_VERSION {
            return Err(RegistryValidationError::new(format!(
                "unsupported schema_version {}; expected {}",
                self.schema_version, REGISTRY_SCHEMA_VERSION
            )));
        }
        if !valid_semver(&self.registry_version) {
            return Err(RegistryValidationError::new(
                "registry_version must be numeric major.minor.patch",
            ));
        }
        if self.generated_at.len() != 10
            || self.generated_at.as_bytes().get(4) != Some(&b'-')
            || self.generated_at.as_bytes().get(7) != Some(&b'-')
        {
            return Err(RegistryValidationError::new(
                "generated_at must use YYYY-MM-DD format",
            ));
        }
        if self.completeness_note.trim().is_empty() {
            return Err(RegistryValidationError::new(
                "completeness_note is required to prevent silent inventory overclaims",
            ));
        }
        if self.evidence_classes.is_empty() {
            return Err(RegistryValidationError::new(
                "registry must declare its supported evidence classes",
            ));
        }

        let declared_classes: BTreeSet<_> = self.evidence_classes.iter().copied().collect();
        if declared_classes.len() != self.evidence_classes.len() {
            return Err(RegistryValidationError::new(
                "registry evidence_classes contains duplicates",
            ));
        }

        let mut benchmark_ids = BTreeSet::new();
        for benchmark in &self.benchmarks {
            if !benchmark_ids.insert(benchmark.id.as_str()) {
                return Err(RegistryValidationError::new(format!(
                    "duplicate benchmark id: {}",
                    benchmark.id
                )));
            }
            validate_benchmark(benchmark, &declared_classes)?;
        }
        if self.benchmarks.is_empty() {
            return Err(RegistryValidationError::new(
                "registry must contain at least one benchmark definition",
            ));
        }

        Ok(())
    }
}

impl PsychBenchExtensionRegistry {
    pub fn from_json(json: &str) -> Result<Self, RegistryValidationError> {
        let registry: Self = serde_json::from_str(json).map_err(|error| {
            RegistryValidationError::new(format!("extension registry JSON: {error}"))
        })?;
        registry.validate()?;
        Ok(registry)
    }

    pub fn bundled() -> Result<Self, RegistryValidationError> {
        Self::from_json(EXTENSION_REGISTRY_JSON)
    }

    /// Fail-closed claim and provenance validation for the source-only
    /// extension inventory. A source test count never means tests executed.
    pub fn validate(&self) -> Result<(), RegistryValidationError> {
        if self.registry_id != "org.luminousdynamics.symthaea.psychbench.extensions" {
            return Err(RegistryValidationError::new(
                "unexpected extension registry_id",
            ));
        }
        if self.schema_version != EXTENSION_REGISTRY_SCHEMA_VERSION {
            return Err(RegistryValidationError::new(format!(
                "unsupported extension schema_version {}; expected {}",
                self.schema_version, EXTENSION_REGISTRY_SCHEMA_VERSION
            )));
        }
        if self.maturity != RegistryMaturity::PilotIncomplete {
            return Err(RegistryValidationError::new(
                "extension registry must remain pilot_incomplete until full inventory reconciliation",
            ));
        }
        if !valid_semver(&self.registry_version) {
            return Err(RegistryValidationError::new(
                "extension registry_version must be numeric major.minor.patch",
            ));
        }
        if self.generated_at.len() != 10
            || self.generated_at.as_bytes().get(4) != Some(&b'-')
            || self.generated_at.as_bytes().get(7) != Some(&b'-')
        {
            return Err(RegistryValidationError::new(
                "extension generated_at must use YYYY-MM-DD format",
            ));
        }
        if self.completeness_note.trim().is_empty() {
            return Err(RegistryValidationError::new(
                "extension completeness_note is required",
            ));
        }
        if self.extensions.is_empty() {
            return Err(RegistryValidationError::new(
                "extension registry must contain at least one entry",
            ));
        }

        let mut ids = BTreeSet::new();
        let mut paths = BTreeSet::new();
        for extension in &self.extensions {
            if !valid_stable_id(&extension.id) || !ids.insert(extension.id.as_str()) {
                return Err(RegistryValidationError::new(format!(
                    "extension {} has an invalid or duplicate stable ID",
                    extension.id
                )));
            }
            if extension.name.trim().is_empty() || extension.domain.trim().is_empty() {
                return Err(RegistryValidationError::new(format!(
                    "extension {} has empty name/domain metadata",
                    extension.id
                )));
            }
            if !extension
                .implementation_path
                .starts_with("crates/domains/symthaea-psych-bench/")
                || extension
                    .implementation_path
                    .split('/')
                    .any(|part| part == "..")
            {
                return Err(RegistryValidationError::new(format!(
                    "extension {} has an unsafe or out-of-crate implementation path",
                    extension.id
                )));
            }
            if !paths.insert(extension.implementation_path.as_str()) {
                return Err(RegistryValidationError::new(format!(
                    "multiple extension entries claim the same implementation path: {}",
                    extension.implementation_path
                )));
            }
            if extension.evidence_classes.len() != 1
                || extension.evidence_classes[0] != EvidenceClass::SyntheticMechanism
            {
                return Err(RegistryValidationError::new(format!(
                    "extension {} must remain synthetic_mechanism-only until an external adapter is qualified",
                    extension.id
                )));
            }
            if extension.validation_status == BenchmarkValidationStatus::Unvalidated
                && extension.test_execution_status != ExtensionTestExecutionStatus::NotExecuted
            {
                return Err(RegistryValidationError::new(format!(
                    "extension {} has inconsistent validation/test execution status",
                    extension.id
                )));
            }
            if extension.validation_status != BenchmarkValidationStatus::Unvalidated
                && extension.test_execution_status == ExtensionTestExecutionStatus::NotExecuted
            {
                return Err(RegistryValidationError::new(format!(
                    "extension {} cannot claim executed validation while its tests are not executed",
                    extension.id
                )));
            }
            if extension.source_test_count == 0
                || extension.metric_families.is_empty()
                || extension.pending.is_empty()
                || extension.claim_eligibility.note.trim().is_empty()
            {
                return Err(RegistryValidationError::new(format!(
                    "extension {} has incomplete test/metric/pending/claim metadata",
                    extension.id
                )));
            }

            let claims = &extension.claim_eligibility;
            if claims.human_normative
                || claims.external_comparison
                || claims.sota
                || claims.consciousness
            {
                return Err(RegistryValidationError::new(format!(
                    "extension {} overclaims human, external, SOTA, or consciousness evidence",
                    extension.id
                )));
            }
            if extension
                .evidence_classes
                .contains(&EvidenceClass::HumanNormed)
            {
                return Err(RegistryValidationError::new(format!(
                    "extension {} cannot claim human_normed evidence in this source-only registry",
                    extension.id
                )));
            }
        }
        Ok(())
    }

    /// Verify each implementation exists and the recorded source test count
    /// still matches its #[test] attributes. This does not execute those tests.
    pub fn validate_sources(
        &self,
        crate_root: &std::path::Path,
    ) -> Result<(), RegistryValidationError> {
        self.validate()?;
        for extension in &self.extensions {
            let relative = extension
                .implementation_path
                .strip_prefix("crates/domains/symthaea-psych-bench/")
                .ok_or_else(|| {
                    RegistryValidationError::new(format!(
                        "extension {} implementation path is outside the PsychBench crate",
                        extension.id
                    ))
                })?;
            let source_path = crate_root.join(relative);
            let source = std::fs::read_to_string(&source_path).map_err(|error| {
                RegistryValidationError::new(format!(
                    "cannot read source for extension {} at {}: {error}",
                    extension.id,
                    source_path.display()
                ))
            })?;
            let observed_test_count = source.matches("#[test]").count();
            if observed_test_count != extension.source_test_count {
                return Err(RegistryValidationError::new(format!(
                    "extension {} declares {} source tests but {} #[test] attributes are present",
                    extension.id, extension.source_test_count, observed_test_count
                )));
            }
        }
        Ok(())
    }
}

fn validate_benchmark(
    benchmark: &BenchmarkDefinition,
    declared_classes: &BTreeSet<EvidenceClass>,
) -> Result<(), RegistryValidationError> {
    if !valid_stable_id(&benchmark.id) {
        return Err(RegistryValidationError::new(format!(
            "invalid stable benchmark id: {}",
            benchmark.id
        )));
    }
    if !valid_semver(&benchmark.version) {
        return Err(RegistryValidationError::new(format!(
            "benchmark {} has invalid version",
            benchmark.id
        )));
    }
    if benchmark.benchmark_name.trim().is_empty()
        || benchmark.domain.trim().is_empty()
        || benchmark.construct_card.construct.trim().is_empty()
        || benchmark
            .construct_card
            .operationalization
            .trim()
            .is_empty()
    {
        return Err(RegistryValidationError::new(format!(
            "benchmark {} has incomplete construct metadata",
            benchmark.id
        )));
    }
    if !benchmark
        .implementation_path
        .starts_with("crates/domains/symthaea-psych-bench/")
        || benchmark
            .implementation_path
            .split('/')
            .any(|segment| segment == "..")
    {
        return Err(RegistryValidationError::new(format!(
            "benchmark {} has unsafe or out-of-crate implementation_path",
            benchmark.id
        )));
    }
    if benchmark.evidence_classes.is_empty()
        || benchmark
            .evidence_classes
            .iter()
            .any(|class| !declared_classes.contains(class))
    {
        return Err(RegistryValidationError::new(format!(
            "benchmark {} uses missing or undeclared evidence classes",
            benchmark.id
        )));
    }
    if benchmark.metrics.is_empty() {
        return Err(RegistryValidationError::new(format!(
            "benchmark {} has no metric definitions",
            benchmark.id
        )));
    }
    if !benchmark
        .evidence_classes
        .contains(&EvidenceClass::HumanNormed)
        && !benchmark
            .comparison_eligibility
            .human_normative
            .contains("not_eligible")
    {
        return Err(RegistryValidationError::new(format!(
            "benchmark {} claims human-norm eligibility without human_normed evidence",
            benchmark.id
        )));
    }

    let mut metric_ids = BTreeSet::new();
    for metric in &benchmark.metrics {
        if metric.id.trim().is_empty() || !metric_ids.insert(metric.id.as_str()) {
            return Err(RegistryValidationError::new(format!(
                "benchmark {} has an empty or duplicate metric id: {}",
                benchmark.id, metric.id
            )));
        }
        if metric.key.is_some() == metric.key_pattern.is_some() {
            return Err(RegistryValidationError::new(format!(
                "metric {} in {} must define exactly one of key or key_pattern",
                metric.id, benchmark.id
            )));
        }
        if metric.unit.trim().is_empty() || metric.estimand.trim().is_empty() {
            return Err(RegistryValidationError::new(format!(
                "metric {} in {} has missing unit/estimand",
                metric.id, benchmark.id
            )));
        }
        if !metric.bounds.lower.is_finite()
            || metric
                .bounds
                .upper
                .is_some_and(|upper| !upper.is_finite() || upper < metric.bounds.lower)
        {
            return Err(RegistryValidationError::new(format!(
                "metric {} in {} has invalid bounds",
                metric.id, benchmark.id
            )));
        }
        if metric.validation_status == MetricValidationStatus::SemanticsNeedsAudit
            && !metric.comparison_status.contains("not_eligible")
        {
            return Err(RegistryValidationError::new(format!(
                "metric {} in {} needs audit but is not excluded from comparison",
                metric.id, benchmark.id
            )));
        }
    }

    Ok(())
}

fn valid_semver(value: &str) -> bool {
    let parts: Vec<_> = value.split('.').collect();
    parts.len() == 3
        && parts
            .iter()
            .all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()))
}

fn valid_stable_id(value: &str) -> bool {
    !value.is_empty()
        && value.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || b"._-".contains(&byte)
        })
        && value.as_bytes()[0].is_ascii_lowercase()
}

/// Resolve registry key syntax to source fragments.
///
/// Numeric placeholders like `nback_{n}::hit_rate` correspond to Rust
/// `format!("nback_{}::hit_rate", n)`; enumerated placeholders such as
/// `{congruent,incongruent,neutral}` are checked as alternatives.
fn metric_source_fragments(metric: &MetricDefinition) -> Vec<String> {
    if let Some(key) = &metric.key {
        return vec![key.clone()];
    }
    let Some(pattern) = &metric.key_pattern else {
        return Vec::new();
    };

    let Some(open) = pattern.find('{') else {
        return vec![pattern.clone()];
    };
    let Some(relative_close) = pattern[open + 1..].find('}') else {
        return vec![pattern.clone()];
    };
    let close = open + 1 + relative_close;
    let placeholder = &pattern[open + 1..close];
    let prefix = &pattern[..open];
    let suffix = &pattern[close + 1..];

    if metric.parameters.is_some() {
        return vec![format!("{prefix}{{}}{{suffix}")];
    }

    if placeholder.contains(',') {
        return placeholder
            .split(',')
            .map(|alternative| format!("{prefix}{alternative}{suffix}"))
            .collect();
    }

    vec![format!("{prefix}{{}}{{suffix}")]
}

fn validate_metric_keys_against_source(
    registry: &PsychBenchRegistry,
    crate_root: &std::path::Path,
) -> Result<(), RegistryValidationError> {
    for benchmark in &registry.benchmarks {
        let relative = benchmark
            .implementation_path
            .strip_prefix("crates/domains/symthaea-psych-bench/")
            .ok_or_else(|| {
                RegistryValidationError::new(format!(
                    "benchmark {} has an implementation path outside this crate",
                    benchmark.id
                ))
            })?;
        let source_path = crate_root.join(relative);
        let source = std::fs::read_to_string(&source_path).map_err(|error| {
            RegistryValidationError::new(format!(
                "cannot read implementation for {} at {}: {error}",
                benchmark.id,
                source_path.display()
            ))
        })?;

        for metric in &benchmark.metrics {
            let fragments = metric_source_fragments(metric);
            if fragments.is_empty() || fragments.iter().any(|fragment| !source.contains(fragment)) {
                return Err(RegistryValidationError::new(format!(
                    "metric selector for {} / {} does not match implementation source: {:?}",
                    benchmark.id, metric.id, fragments
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_extension_registry_is_narrow_and_claim_bounded() {
        let registry =
            PsychBenchExtensionRegistry::bundled().expect("extension registry should validate");
        assert_eq!(registry.schema_version, EXTENSION_REGISTRY_SCHEMA_VERSION);
        assert_eq!(registry.maturity, RegistryMaturity::PilotIncomplete);
        assert_eq!(registry.extensions.len(), 4);
        assert_eq!(
            registry
                .extensions
                .iter()
                .map(|entry| entry.source_test_count)
                .sum::<usize>(),
            112
        );
        assert!(registry.extensions.iter().all(|entry| {
            entry.validation_status == BenchmarkValidationStatus::Unvalidated
                && entry.test_execution_status == ExtensionTestExecutionStatus::NotExecuted
                && !entry.claim_eligibility.human_normative
                && !entry.claim_eligibility.external_comparison
                && !entry.claim_eligibility.sota
                && !entry.claim_eligibility.consciousness
        }));
    }

    #[test]
    fn extension_registry_schema_is_valid_json_schema_document() {
        let schema: serde_json::Value = serde_json::from_str(EXTENSION_REGISTRY_SCHEMA_JSON)
            .expect("extension schema JSON should parse");
        assert_eq!(
            schema["$schema"].as_str(),
            Some("https://json-schema.org/draft/2020-12/schema")
        );
        assert!(schema["properties"]["extensions"].is_object());
        assert!(
            schema["properties"]["extensions"]["items"]["properties"]["claim_eligibility"]
                .is_object()
        );
    }

    #[test]
    fn extension_registry_source_paths_and_test_counts_match_files() {
        let registry =
            PsychBenchExtensionRegistry::bundled().expect("extension registry should validate");
        let crate_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        registry
            .validate_sources(&crate_root)
            .expect("implementation paths and source test counts should match");
    }

    #[test]
    fn extension_registry_rejects_sota_eligibility_without_qualification() {
        let mut registry =
            PsychBenchExtensionRegistry::bundled().expect("extension registry should validate");
        registry.extensions[0].claim_eligibility.sota = true;
        let error = registry
            .validate()
            .expect_err("unqualified SOTA claim must fail closed");
        assert!(error.message.contains("overclaims"));
    }

    #[test]
    fn extension_registry_rejects_source_test_count_drift() {
        let mut registry =
            PsychBenchExtensionRegistry::bundled().expect("extension registry should validate");
        registry.extensions[0].source_test_count += 1;
        let crate_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let error = registry
            .validate_sources(&crate_root)
            .expect_err("source test count drift must fail closed");
        assert!(error.message.contains("source tests"));
    }

    #[test]
    fn extension_registry_rejects_claiming_tests_ran_while_unvalidated() {
        let mut registry =
            PsychBenchExtensionRegistry::bundled().expect("extension registry should validate");
        registry.extensions[0].test_execution_status = ExtensionTestExecutionStatus::Passed;
        let error = registry
            .validate()
            .expect_err("inconsistent validation status must fail closed");
        assert!(error.message.contains("inconsistent"));
    }

    #[test]
    fn bundled_pilot_registry_parses_and_validates() {
        let registry = PsychBenchRegistry::pilot().expect("pilot registry should validate");
        assert_eq!(registry.schema_version, REGISTRY_SCHEMA_VERSION);
        assert_eq!(registry.maturity, RegistryMaturity::PilotIncomplete);
        assert_eq!(registry.benchmarks.len(), 8);
        assert_eq!(
            registry
                .benchmarks
                .iter()
                .map(|benchmark| benchmark.metrics.len())
                .sum::<usize>(),
            44
        );
    }

    #[test]
    fn bundled_json_schema_is_valid_json_and_matches_the_registry_draft() {
        let schema: serde_json::Value =
            serde_json::from_str(PILOT_REGISTRY_SCHEMA_JSON).expect("schema JSON should parse");
        assert_eq!(
            schema["$schema"].as_str(),
            Some("https://json-schema.org/draft/2020-12/schema")
        );
        assert!(schema["$defs"]["benchmark"].is_object());
        assert_eq!(
            schema["$defs"]["metric"]["properties"]["validation_status"]["enum"]
                .as_array()
                .expect("metric validation status enum")
                .len(),
            4
        );
    }

    #[test]
    fn selective_control_entry_is_explicitly_synthetic_and_not_normed() {
        let registry = PsychBenchRegistry::pilot().expect("pilot registry");
        let benchmark = registry
            .benchmarks
            .iter()
            .find(|benchmark| benchmark.id == "metacognition.selective_control")
            .expect("selective control entry");

        assert_eq!(
            benchmark.validation_status,
            BenchmarkValidationStatus::Unvalidated
        );
        assert!(
            benchmark
                .evidence_classes
                .contains(&EvidenceClass::SyntheticMechanism)
        );
        assert_eq!(benchmark.metrics.len(), 10);
        assert!(
            benchmark
                .comparison_eligibility
                .inter_system_same_protocol
                .contains("not_eligible")
        );
        assert!(
            benchmark
                .comparison_eligibility
                .human_normative
                .contains("not_eligible")
        );
    }

    #[test]
    fn pilot_implementation_paths_exist_in_this_crate() {
        let registry = PsychBenchRegistry::pilot().expect("pilot registry");
        let crate_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        for benchmark in &registry.benchmarks {
            let relative = benchmark
                .implementation_path
                .strip_prefix("crates/domains/symthaea-psych-bench/")
                .expect("path prefix checked by registry validator");
            assert!(
                crate_root.join(relative).is_file(),
                "missing implementation for {}: {}",
                benchmark.id,
                benchmark.implementation_path
            );
        }
    }

    #[test]
    fn pilot_metric_keys_match_registered_implementation_sources() {
        let registry = PsychBenchRegistry::pilot().expect("pilot registry");
        let crate_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        validate_metric_keys_against_source(&registry, &crate_root)
            .expect("all pilot metric keys should exist in their implementation source");
    }

    #[test]
    fn registry_rejects_duplicate_benchmark_ids() {
        let mut registry = PsychBenchRegistry::pilot().expect("pilot registry");
        let duplicate = registry.benchmarks[0].clone();
        registry.benchmarks.push(duplicate);
        let error = registry
            .validate()
            .expect_err("duplicate ID must fail closed");
        assert!(error.message.contains("duplicate benchmark id"));
    }

    #[test]
    fn registry_rejects_invalid_metric_bounds() {
        let mut registry = PsychBenchRegistry::pilot().expect("pilot registry");
        registry.benchmarks[0].metrics[0].bounds = MetricBounds {
            lower: 1.0,
            upper: Some(0.0),
        };
        let error = registry.validate().expect_err("reversed bounds must fail");
        assert!(error.message.contains("invalid bounds"));
    }

    #[test]
    fn registry_rejects_human_norm_claim_without_human_evidence() {
        let mut registry = PsychBenchRegistry::pilot().expect("pilot registry");
        registry.benchmarks[0]
            .comparison_eligibility
            .human_normative = "eligible".to_string();
        let error = registry
            .validate()
            .expect_err("unsupported human-norm claim must fail");
        assert!(error.message.contains("human_normed evidence"));
    }

    #[test]
    fn registry_rejects_metric_with_both_or_neither_selectors() {
        let mut registry = PsychBenchRegistry::pilot().expect("pilot registry");
        registry.benchmarks[0].metrics[0].key_pattern = None;
        let error = registry
            .validate()
            .expect_err("metric selector ambiguity must fail");
        assert!(error.message.contains("exactly one"));
    }
}
