// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
//! Versioned benchmark profiles, execution receipts, and external comparator contracts.
//!
//! Validation checks declared identity and resource consistency. It does not authenticate
//! external sources, enforce licenses, or prove provider-internal execution.

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const PROFILE_SCHEMA_V1: &str = "mel-music-benchmark-profile-v1";
pub const RUN_SCHEMA_V1: &str = "mel-music-benchmark-run-v1";
pub const CATALOG_SCHEMA_V1: &str = "mel-music-benchmark-catalog-v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProtocolClassV1 {
    OfficialExternal,
    ExternalExtension,
    InternalSynthetic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RightsStatusV1 {
    ApprovedForEvaluation,
    EvaluationOnly,
    ReviewRequired,
    Unknown,
    InternalSyntheticOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UsagePurposeV1 {
    Evaluation,
    InternalFixtureValidation,
    Training,
    PublicRedistribution,
    CommercialUse,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricDirectionV1 {
    HigherIsBetter,
    LowerIsBetter,
    TargetRange,
    DescriptiveOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComparisonModeV1 {
    MatchedCapabilityBudget,
    MatchedLatencyBudget,
    MatchedMonetaryBudget,
    ProtocolOnly,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceReferenceV1 {
    pub title: String,
    pub canonical_url: Option<String>,
    pub published_on: Option<String>,
    pub retrieved_on: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RightsPolicyV1 {
    pub status: RightsStatusV1,
    pub permitted_purposes: Vec<UsagePurposeV1>,
    pub manifest_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetContractV1 {
    pub dataset_id: String,
    pub dataset_version: String,
    pub split_id: String,
    pub split_sha256: String,
    pub rights: RightsPolicyV1,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScorerIdentityV1 {
    pub scorer_id: String,
    pub scorer_version: String,
    pub implementation_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricDefinitionV1 {
    pub metric_id: String,
    pub definition: String,
    pub unit: String,
    pub direction: MetricDirectionV1,
    pub denominator: String,
    pub official_native_metric: bool,
    pub native_metric_name: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceBudgetV1 {
    pub max_model_calls: Option<u64>,
    pub max_tool_calls: Option<u64>,
    pub max_retry_calls: Option<u64>,
    pub max_input_audio_ms: Option<u64>,
    pub max_output_tokens: Option<u64>,
    pub max_wall_time_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComparisonContractV1 {
    pub mode: ComparisonModeV1,
    pub preprocessing_sha256: String,
    pub prompt_policy_sha256: String,
    pub retry_policy_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClaimCeilingV1 {
    pub allowed_claims: Vec<String>,
    pub prohibited_claims: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkProfileV1 {
    pub schema_version: String,
    pub benchmark_id: String,
    pub benchmark_version: String,
    pub profile_id: String,
    pub protocol_class: ProtocolClassV1,
    pub source: SourceReferenceV1,
    pub dataset: DatasetContractV1,
    pub scorer: ScorerIdentityV1,
    pub metrics: Vec<MetricDefinitionV1>,
    pub budget: ResourceBudgetV1,
    pub comparison: ComparisonContractV1,
    pub claim_ceiling: ClaimCeilingV1,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelIdentityV1 {
    pub provider_class: String,
    pub model_id: String,
    pub model_version: String,
    pub adapter_sha256: String,
    pub configuration_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceObservationV1 {
    pub model_calls: Option<u64>,
    pub tool_calls: Option<u64>,
    pub retry_calls: Option<u64>,
    pub input_audio_ms: Option<u64>,
    pub output_tokens: Option<u64>,
    pub wall_time_ms: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatusV1 {
    Completed,
    Timeout,
    ProviderError,
    ParseFailure,
    Abstained,
    Cancelled,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkRunV1 {
    pub schema_version: String,
    pub run_id: String,
    pub profile_sha256: String,
    pub benchmark_id: String,
    pub benchmark_version: String,
    pub split_id: String,
    pub split_sha256: String,
    pub scorer_sha256: String,
    pub preprocessing_sha256: String,
    pub prompt_policy_sha256: String,
    pub retry_policy_sha256: String,
    pub model: ModelIdentityV1,
    pub actual_resources: ResourceObservationV1,
    pub status: RunStatusV1,
    pub output_artifact_sha256: Option<String>,
    pub score_artifact_sha256: Option<String>,
    pub failure_code: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegistryErrorV1 {
    WrongProfileSchema,
    WrongRunSchema,
    WrongCatalogSchema,
    EmptyField(&'static str),
    InvalidDigest(&'static str),
    InvalidDate(&'static str),
    EmptyMetrics,
    DuplicateMetric(String),
    DuplicateProduct(String),
    MissingNativeMetricName(String),
    InternalRightsMismatch,
    EvaluationNotPermitted,
    ProfileDigestMismatch,
    ProfileMismatch(&'static str),
    MissingResource(&'static str),
    ResourceOverrun(&'static str),
    InvalidRunDisposition,
    DuplicateUsagePurpose,
}

impl std::fmt::Display for RegistryErrorV1 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for RegistryErrorV1 {}

fn nonempty(value: &str, field: &'static str) -> Result<(), RegistryErrorV1> {
    if value.trim().is_empty() {
        return Err(RegistryErrorV1::EmptyField(field));
    }
    Ok(())
}

fn valid_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn check_digest(value: &str, field: &'static str) -> Result<(), RegistryErrorV1> {
    if !valid_digest(value) {
        return Err(RegistryErrorV1::InvalidDigest(field));
    }
    Ok(())
}

fn valid_date(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return false;
    }
    if !bytes
        .iter()
        .enumerate()
        .all(|(index, byte)| index == 4 || index == 7 || byte.is_ascii_digit())
    {
        return false;
    }
    let year = value[0..4].parse::<u32>().unwrap_or(0);
    let month = value[5..7].parse::<u32>().unwrap_or(0);
    let day = value[8..10].parse::<u32>().unwrap_or(0);
    if year == 0 || !(1..=12).contains(&month) {
        return false;
    }
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let month_days = match month {
        2 if leap => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    };
    (1..=month_days).contains(&day)
}

fn check_date(value: &str, field: &'static str) -> Result<(), RegistryErrorV1> {
    if !valid_date(value) {
        return Err(RegistryErrorV1::InvalidDate(field));
    }
    Ok(())
}

pub fn validate_profile_v1(profile: &BenchmarkProfileV1) -> Result<(), RegistryErrorV1> {
    if profile.schema_version != PROFILE_SCHEMA_V1 {
        return Err(RegistryErrorV1::WrongProfileSchema);
    }
    for (value, field) in [
        (profile.benchmark_id.as_str(), "benchmark_id"),
        (profile.benchmark_version.as_str(), "benchmark_version"),
        (profile.profile_id.as_str(), "profile_id"),
        (profile.source.title.as_str(), "source.title"),
        (profile.dataset.dataset_id.as_str(), "dataset.dataset_id"),
        (
            profile.dataset.dataset_version.as_str(),
            "dataset.dataset_version",
        ),
        (profile.dataset.split_id.as_str(), "dataset.split_id"),
        (profile.scorer.scorer_id.as_str(), "scorer.scorer_id"),
        (
            profile.scorer.scorer_version.as_str(),
            "scorer.scorer_version",
        ),
    ] {
        nonempty(value, field)?;
    }
    check_date(&profile.source.retrieved_on, "source.retrieved_on")?;
    if matches!(
        profile.protocol_class,
        ProtocolClassV1::OfficialExternal | ProtocolClassV1::ExternalExtension
    ) {
        nonempty(
            profile.source.canonical_url.as_deref().unwrap_or(""),
            "source.canonical_url",
        )?;
        check_date(
            profile.source.published_on.as_deref().unwrap_or(""),
            "source.published_on",
        )?;
    }
    check_digest(&profile.dataset.split_sha256, "dataset.split_sha256")?;
    check_digest(
        &profile.dataset.rights.manifest_sha256,
        "rights.manifest_sha256",
    )?;
    let mut purposes = BTreeSet::new();
    for purpose in &profile.dataset.rights.permitted_purposes {
        if !purposes.insert(*purpose) {
            return Err(RegistryErrorV1::DuplicateUsagePurpose);
        }
    }
    check_digest(
        &profile.scorer.implementation_sha256,
        "scorer.implementation_sha256",
    )?;

    if profile.protocol_class == ProtocolClassV1::InternalSynthetic
        && profile.dataset.rights.status != RightsStatusV1::InternalSyntheticOnly
    {
        return Err(RegistryErrorV1::InternalRightsMismatch);
    }
    if profile.metrics.is_empty() {
        return Err(RegistryErrorV1::EmptyMetrics);
    }
    let mut metric_ids = BTreeSet::new();
    for metric in &profile.metrics {
        nonempty(&metric.metric_id, "metric.metric_id")?;
        nonempty(&metric.definition, "metric.definition")?;
        nonempty(&metric.unit, "metric.unit")?;
        nonempty(&metric.denominator, "metric.denominator")?;
        if !metric_ids.insert(metric.metric_id.as_str()) {
            return Err(RegistryErrorV1::DuplicateMetric(metric.metric_id.clone()));
        }
        if metric.official_native_metric
            && metric
                .native_metric_name
                .as_deref()
                .unwrap_or("")
                .is_empty()
        {
            return Err(RegistryErrorV1::MissingNativeMetricName(
                metric.metric_id.clone(),
            ));
        }
    }
    if profile.budget.max_model_calls.is_none() || profile.budget.max_wall_time_ms.is_none() {
        return Err(RegistryErrorV1::EmptyField(
            "required_model_and_wall_time_budget",
        ));
    }
    if profile.claim_ceiling.allowed_claims.is_empty()
        || profile.claim_ceiling.prohibited_claims.is_empty()
    {
        return Err(RegistryErrorV1::EmptyField("claim_ceiling"));
    }
    check_digest(
        &profile.comparison.preprocessing_sha256,
        "preprocessing_sha256",
    )?;
    check_digest(
        &profile.comparison.prompt_policy_sha256,
        "prompt_policy_sha256",
    )?;
    check_digest(
        &profile.comparison.retry_policy_sha256,
        "retry_policy_sha256",
    )?;
    Ok(())
}

fn enforce_resource(
    actual: Option<u64>,
    maximum: Option<u64>,
    field: &'static str,
) -> Result<(), RegistryErrorV1> {
    if let Some(limit) = maximum {
        let value = actual.ok_or(RegistryErrorV1::MissingResource(field))?;
        if value > limit {
            return Err(RegistryErrorV1::ResourceOverrun(field));
        }
    }
    Ok(())
}

/// Validate a run against a profile and the SHA-256 of the exact profile bytes.
///
/// The caller must calculate `expected_profile_sha256` from the exact canonical
/// profile artifact that was loaded. This validator checks that the run repeats
/// that commitment; it does not reconstruct or authenticate the original file bytes.
pub fn validate_run_v1(
    profile: &BenchmarkProfileV1,
    expected_profile_sha256: &str,
    run: &BenchmarkRunV1,
) -> Result<(), RegistryErrorV1> {
    validate_profile_v1(profile)?;
    if run.schema_version != RUN_SCHEMA_V1 {
        return Err(RegistryErrorV1::WrongRunSchema);
    }
    nonempty(&run.run_id, "run_id")?;
    nonempty(&run.model.provider_class, "model.provider_class")?;
    nonempty(&run.model.model_id, "model.model_id")?;
    nonempty(&run.model.model_version, "model.model_version")?;

    for (value, field) in [
        (expected_profile_sha256, "expected_profile_sha256"),
        (run.profile_sha256.as_str(), "profile_sha256"),
        (run.split_sha256.as_str(), "split_sha256"),
        (run.scorer_sha256.as_str(), "scorer_sha256"),
        (run.preprocessing_sha256.as_str(), "preprocessing_sha256"),
        (run.prompt_policy_sha256.as_str(), "prompt_policy_sha256"),
        (run.retry_policy_sha256.as_str(), "retry_policy_sha256"),
        (run.model.adapter_sha256.as_str(), "model.adapter_sha256"),
        (
            run.model.configuration_sha256.as_str(),
            "model.configuration_sha256",
        ),
    ] {
        check_digest(value, field)?;
    }
    if run.profile_sha256 != expected_profile_sha256 {
        return Err(RegistryErrorV1::ProfileDigestMismatch);
    }

    for (actual, expected, field) in [
        (
            run.benchmark_id.as_str(),
            profile.benchmark_id.as_str(),
            "benchmark_id",
        ),
        (
            run.benchmark_version.as_str(),
            profile.benchmark_version.as_str(),
            "benchmark_version",
        ),
        (
            run.split_id.as_str(),
            profile.dataset.split_id.as_str(),
            "split_id",
        ),
        (
            run.split_sha256.as_str(),
            profile.dataset.split_sha256.as_str(),
            "split_sha256",
        ),
        (
            run.scorer_sha256.as_str(),
            profile.scorer.implementation_sha256.as_str(),
            "scorer_sha256",
        ),
        (
            run.preprocessing_sha256.as_str(),
            profile.comparison.preprocessing_sha256.as_str(),
            "preprocessing_sha256",
        ),
        (
            run.prompt_policy_sha256.as_str(),
            profile.comparison.prompt_policy_sha256.as_str(),
            "prompt_policy_sha256",
        ),
        (
            run.retry_policy_sha256.as_str(),
            profile.comparison.retry_policy_sha256.as_str(),
            "retry_policy_sha256",
        ),
    ] {
        if actual != expected {
            return Err(RegistryErrorV1::ProfileMismatch(field));
        }
    }

    let evaluation_allowed = profile
        .dataset
        .rights
        .permitted_purposes
        .contains(&UsagePurposeV1::Evaluation);
    let fixture_allowed = profile
        .dataset
        .rights
        .permitted_purposes
        .contains(&UsagePurposeV1::InternalFixtureValidation);
    match profile.protocol_class {
        ProtocolClassV1::InternalSynthetic if !fixture_allowed => {
            return Err(RegistryErrorV1::EvaluationNotPermitted);
        }
        ProtocolClassV1::OfficialExternal | ProtocolClassV1::ExternalExtension
            if !matches!(
                profile.dataset.rights.status,
                RightsStatusV1::ApprovedForEvaluation | RightsStatusV1::EvaluationOnly
            ) || !evaluation_allowed =>
        {
            return Err(RegistryErrorV1::EvaluationNotPermitted);
        }
        _ => {}
    }

    enforce_resource(
        run.actual_resources.model_calls,
        profile.budget.max_model_calls,
        "model_calls",
    )?;
    enforce_resource(
        run.actual_resources.tool_calls,
        profile.budget.max_tool_calls,
        "tool_calls",
    )?;
    enforce_resource(
        run.actual_resources.retry_calls,
        profile.budget.max_retry_calls,
        "retry_calls",
    )?;
    enforce_resource(
        run.actual_resources.input_audio_ms,
        profile.budget.max_input_audio_ms,
        "input_audio_ms",
    )?;
    enforce_resource(
        run.actual_resources.output_tokens,
        profile.budget.max_output_tokens,
        "output_tokens",
    )?;
    enforce_resource(
        run.actual_resources.wall_time_ms,
        profile.budget.max_wall_time_ms,
        "wall_time_ms",
    )?;

    match run.status {
        RunStatusV1::Completed => {
            check_digest(
                run.output_artifact_sha256.as_deref().unwrap_or(""),
                "output_artifact_sha256",
            )?;
            check_digest(
                run.score_artifact_sha256.as_deref().unwrap_or(""),
                "score_artifact_sha256",
            )?;
            if run.failure_code.is_some() {
                return Err(RegistryErrorV1::InvalidRunDisposition);
            }
        }
        _ => {
            if run.score_artifact_sha256.is_some()
                || run.failure_code.as_deref().unwrap_or("").is_empty()
            {
                return Err(RegistryErrorV1::InvalidRunDisposition);
            }
            if let Some(value) = run.output_artifact_sha256.as_deref() {
                check_digest(value, "output_artifact_sha256")?;
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PublishedEvidenceStatusV1 {
    PaperReported,
    MaintainerVerified,
    IndependentlyReproduced,
    ProtocolOnly,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublishedMetricV1 {
    pub metric_id: String,
    pub value: f64,
    pub unit: String,
    pub evidence_status: PublishedEvidenceStatusV1,
    /// Number of evaluated examples/independent units when reported, not the
    /// number of models/baselines participating in a leaderboard comparison.
    pub sample_size: Option<u64>,
    pub note: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExternalBenchmarkEntryV1 {
    pub benchmark_id: String,
    pub title: String,
    pub published_on: String,
    pub canonical_url: String,
    pub task_family: String,
    pub protocol_notes: String,
    pub metrics: Vec<PublishedMetricV1>,
    pub comparability_warning: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProductCapabilityComparatorV1 {
    pub product_id: String,
    pub product_name: String,
    pub publisher: String,
    pub announced_on: String,
    pub canonical_url: String,
    pub capabilities: Vec<String>,
    pub score_comparability: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkCatalogV1 {
    pub schema_version: String,
    pub updated_on: String,
    pub external_benchmarks: Vec<ExternalBenchmarkEntryV1>,
    pub product_capability_comparators: Vec<ProductCapabilityComparatorV1>,
}

pub fn validate_catalog_v1(catalog: &BenchmarkCatalogV1) -> Result<(), RegistryErrorV1> {
    if catalog.schema_version != CATALOG_SCHEMA_V1 {
        return Err(RegistryErrorV1::WrongCatalogSchema);
    }
    check_date(&catalog.updated_on, "catalog.updated_on")?;

    let mut benchmark_ids = BTreeSet::new();
    for benchmark in &catalog.external_benchmarks {
        nonempty(&benchmark.benchmark_id, "benchmark_id")?;
        if !benchmark_ids.insert(benchmark.benchmark_id.as_str()) {
            return Err(RegistryErrorV1::DuplicateMetric(
                benchmark.benchmark_id.clone(),
            ));
        }
        check_date(&benchmark.published_on, "published_on")?;
        nonempty(&benchmark.title, "benchmark.title")?;
        nonempty(&benchmark.canonical_url, "benchmark.url")?;
        nonempty(&benchmark.task_family, "task_family")?;
        nonempty(&benchmark.protocol_notes, "protocol_notes")?;
        nonempty(&benchmark.comparability_warning, "comparability_warning")?;
        for metric in &benchmark.metrics {
            nonempty(&metric.metric_id, "metric_id")?;
            nonempty(&metric.unit, "metric.unit")?;
            nonempty(&metric.note, "metric.note")?;
            if !metric.value.is_finite() {
                return Err(RegistryErrorV1::EmptyField("non_finite_metric"));
            }
        }
    }

    let mut product_ids = BTreeSet::new();
    for product in &catalog.product_capability_comparators {
        nonempty(&product.product_id, "product_id")?;
        if !product_ids.insert(product.product_id.as_str()) {
            return Err(RegistryErrorV1::DuplicateProduct(
                product.product_id.clone(),
            ));
        }
        nonempty(&product.product_name, "product_name")?;
        nonempty(&product.publisher, "product.publisher")?;
        check_date(&product.announced_on, "announced_on")?;
        nonempty(&product.canonical_url, "product.url")?;
        if product.score_comparability != "not_a_benchmark_score" {
            return Err(RegistryErrorV1::ProfileMismatch(
                "product score comparability",
            ));
        }
        if product.capabilities.is_empty() {
            return Err(RegistryErrorV1::EmptyMetrics);
        }
        for capability in &product.capabilities {
            nonempty(capability, "product.capability")?;
        }
    }
    Ok(())
}
