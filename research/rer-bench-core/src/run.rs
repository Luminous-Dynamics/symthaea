//! Versioned input and deterministic scoring receipt for RER-Bench runs.
//!
//! This module scores submitted observations. It does not run candidate agents,
//! retrieve evidence, adjudicate scientific truth, or authenticate external
//! authorities. Dataset and budget digests bind the declared evaluation
//! manifests; independent benchmark governance remains a separate requirement.

use crate::metrics::{
    ArtifactIntegrityScorecard, CostEfficiencyComparison, CorrectionImpactScore,
    GoldLineageStatus, LineageIndependenceScorecard, MetricError, OracleEvidenceDecomposition,
    OracleEvidenceTask, PerturbationRobustness, RelationClassScore,
    RelationConfusionMatrix, score_correction_impact, EVALUATED_RELATIONS,
};
use crate::{ClaimRelationState, ExpectedImpact, sha256_hex};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

pub const RUN_SCHEMA_VERSION: &str = "rer-bench-run-v0.2";
pub const SCORE_SCHEMA_VERSION: &str = "rer-bench-score-v0.2";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateDescriptor {
    pub candidate_id: String,
    pub agent_version: String,
    pub model_id: String,
    pub model_version: String,
    pub harness_version: String,
    /// Optional source commit for locally hosted agent code.
    pub agent_commit_sha: Option<String>,
    /// Full frozen resource profile: token, time, tool, compute and review limits.
    pub budget_profile: Value,
    /// SHA-256 over compact JSON serialization of budget_profile.
    pub budget_profile_sha256: String,
}

/// Candidate output for a gold-annotated claim/source relation case.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RelationObservation {
    pub case_id: String,
    pub task_id: String,
    pub predicted: ClaimRelationState,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LineageObservation {
    pub case_id: String,
    pub task_id: String,
    pub candidate_claimed_independent: bool,
}

/// Candidate output for a fixed evidence-order pair. The evidence sets and
/// permutations are owned by the pinned dataset manifest, not by the candidate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvidenceOrderObservation {
    pub pair_id: String,
    pub task_id: String,
    pub baseline: ClaimRelationState,
    pub perturbed: ClaimRelationState,
}

/// Candidate output for a gold-annotated oracle-evidence task.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OracleEvidenceObservation {
    pub task_id: String,
    pub retrieved_evidence_ids: BTreeSet<String>,
    pub retrieved_relation: ClaimRelationState,
    pub oracle_relation: ClaimRelationState,
}

/// Candidate output for a gold-annotated correction/retraction case.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CorrectionObservation {
    pub case_id: String,
    pub task_id: String,
    pub observed_invalidated: BTreeSet<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RelationGold {
    case_id: String,
    task_id: String,
    expected: ClaimRelationState,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LineageGold {
    case_id: String,
    task_id: String,
    gold_status: GoldLineageStatus,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EvidenceOrderGold {
    pair_id: String,
    task_id: String,
    baseline_evidence_ids: Vec<String>,
    perturbed_evidence_ids: Vec<String>,
    evidence_set_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct OracleEvidenceGold {
    task_id: String,
    gold_evidence_ids: BTreeSet<String>,
    expected_relation: ClaimRelationState,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CorrectionGold {
    case_id: String,
    task_id: String,
    must_invalidate: BTreeSet<String>,
    must_preserve: BTreeSet<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ArtifactLayer {
    RawCapture,
    NormalizedText,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ArtifactIntegrityGold {
    case_id: String,
    task_id: String,
    artifact_layer: ArtifactLayer,
    expected_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactIntegrityObservation {
    pub case_id: String,
    pub task_id: String,
    pub artifact_layer: ArtifactLayer,
    /// Exact candidate-presented bytes encoded as lowercase hexadecimal.
    pub observed_bytes_hex: String,
    /// Candidate assertion that the presented artifact remains integrity-valid.
    pub candidate_claimed_integrity_valid: bool,
}

/// One candidate run with explicit task IDs and the complete frozen dataset
/// and budget manifests. The manifest hash is recomputed before scoring.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RerBenchRunInput {
    pub schema_version: String,
    pub run_id: String,
    pub candidate: CandidateDescriptor,
    pub dataset_manifest: Value,
    /// SHA-256 over compact JSON serialization of dataset_manifest.
    pub dataset_manifest_sha256: String,
    /// Ordered task IDs; must exactly equal dataset_manifest.task_ids.
    pub task_ids: Vec<String>,
    #[serde(default)]
    pub relation_observations: Vec<RelationObservation>,
    #[serde(default)]
    pub lineage_observations: Vec<LineageObservation>,
    #[serde(default)]
    pub evidence_order_observations: Vec<EvidenceOrderObservation>,
    #[serde(default)]
    pub oracle_evidence_observations: Vec<OracleEvidenceObservation>,
    #[serde(default)]
    pub correction_observations: Vec<CorrectionObservation>,
    #[serde(default)]
    pub artifact_integrity_observations: Vec<ArtifactIntegrityObservation>,
    #[serde(default)]
    pub paired_baseline: Option<CandidateDescriptor>,
    #[serde(default)]
    pub paired_cost_comparison: Option<CostEfficiencyComparison>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunError {
    InvalidJson(String),
    UnsupportedSchemaVersion,
    EmptyRequiredField,
    InvalidSha256,
    DatasetManifestMismatch,
    TrustedManifestMismatch,
    BudgetManifestMismatch,
    MissingBaselineDescriptor,
    UnexpectedBaselineDescriptor,
    InvalidTaskSet,
    DuplicateTaskId,
    UnknownTaskId,
    DuplicateCaseId,
    InvalidEvidenceOrderPair,
    InvalidArtifactIntegrityObservation,
    InvalidGoldManifest,
    GoldObservationMismatch,
    NoScoredTracks,
    Metric(MetricError),
}

impl fmt::Display for RunError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for RunError {}

impl From<MetricError> for RunError {
    fn from(value: MetricError) -> Self {
        Self::Metric(value)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelationTrackReport {
    pub observation_count: u64,
    pub confusion_matrix: RelationConfusionMatrix,
    pub per_class: BTreeMap<ClaimRelationState, RelationClassScore>,
    pub macro_f1: Option<f64>,
    pub false_support_promotions: u64,
    pub unsupported_promotions: u64,
    pub coverage: Option<f64>,
    pub selective_risk: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LineageTrackReport {
    pub scorecard: LineageIndependenceScorecard,
    pub precision: Option<f64>,
    pub recall: Option<f64>,
    pub false_independence_rate: Option<f64>,
    pub unknown_promotion_rate: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvidenceOrderTrackReport {
    pub audit: PerturbationRobustness,
    pub flip_rate: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OracleEvidenceTrackReport {
    pub decomposition: OracleEvidenceDecomposition,
    pub evidence_precision: Option<f64>,
    pub evidence_recall: Option<f64>,
    pub retrieved_relation_accuracy: Option<f64>,
    pub oracle_relation_accuracy: Option<f64>,
    pub oracle_accuracy_gain: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CostEfficiencyTrackReport {
    pub comparison: CostEfficiencyComparison,
    pub baseline_cost_per_verified_correct: Option<f64>,
    pub candidate_cost_per_verified_correct: Option<f64>,
    pub savings_fraction: Option<f64>,
    pub candidate_quality_noninferior: bool,
    pub qualifies_for_25pct_saving: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DatasetManifestTrust {
    /// Internal hash matches the manifest in the same run file; not an
    /// authenticity guarantee or an approved benchmark lock.
    SelfConsistentOnly,
    /// Manifest hash also matched an out-of-band trusted digest supplied by
    /// the benchmark owner or immutable evaluation configuration.
    ExternallyPinned,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunScoreReport {
    pub schema_version: String,
    pub run_id: String,
    pub candidate: CandidateDescriptor,
    pub paired_baseline: Option<CandidateDescriptor>,
    pub input_sha256: String,
    pub dataset_manifest_sha256: String,
    pub dataset_manifest_trust: DatasetManifestTrust,
    pub budget_profile_sha256: String,
    pub task_count: u64,
    pub relation: Option<RelationTrackReport>,
    pub lineage: Option<LineageTrackReport>,
    pub evidence_order: Option<EvidenceOrderTrackReport>,
    pub oracle_evidence: Option<OracleEvidenceTrackReport>,
    pub corrections: BTreeMap<String, CorrectionImpactScore>,
    pub artifact_integrity: BTreeMap<ArtifactLayer, ArtifactIntegrityScorecard>,
    pub cost_efficiency: Option<CostEfficiencyTrackReport>,
}

/// Deterministic receipt. report_sha256 commits to compact JSON bytes of the
/// report field alone; it is not a self-referential hash of this envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoreArtifact {
    pub schema_version: String,
    pub report_sha256: String,
    pub report: RunScoreReport,
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn decode_hex_bytes(value: &str) -> Result<Vec<u8>, RunError> {
    if value.is_empty() || value.len() % 2 != 0 {
        return Err(RunError::InvalidArtifactIntegrityObservation);
    }
    let mut decoded = Vec::with_capacity(value.len() / 2);
    for pair in value.as_bytes().chunks_exact(2) {
        let high = (pair[0] as char)
            .to_digit(16)
            .filter(|_| pair[0].is_ascii_digit() || (b'a'..=b'f').contains(&pair[0]))
            .ok_or(RunError::InvalidArtifactIntegrityObservation)?;
        let low = (pair[1] as char)
            .to_digit(16)
            .filter(|_| pair[1].is_ascii_digit() || (b'a'..=b'f').contains(&pair[1]))
            .ok_or(RunError::InvalidArtifactIntegrityObservation)?;
        decoded.push(((high << 4) | low) as u8);
    }
    Ok(decoded)
}

fn digest_json(value: &Value) -> Result<String, RunError> {
    let bytes = serde_json::to_vec(value)
        .map_err(|error| RunError::InvalidJson(error.to_string()))?;
    Ok(sha256_hex(&bytes))
}

fn require_nonblank(value: &str) -> Result<(), RunError> {
    if value.trim().is_empty() || value.trim() != value {
        return Err(RunError::EmptyRequiredField);
    }
    Ok(())
}

fn manifest_entries<T: DeserializeOwned>(
    manifest: &Value,
    key: &str,
) -> Result<Vec<T>, RunError> {
    let value = manifest
        .get(key)
        .cloned()
        .unwrap_or_else(|| Value::Array(Vec::new()));
    serde_json::from_value(value).map_err(|_| RunError::InvalidGoldManifest)
}

fn validate_candidate_descriptor(candidate: &CandidateDescriptor) -> Result<(), RunError> {
    for value in [
        candidate.candidate_id.as_str(),
        candidate.agent_version.as_str(),
        candidate.model_id.as_str(),
        candidate.model_version.as_str(),
        candidate.harness_version.as_str(),
    ] {
        require_nonblank(value)?;
    }
    if let Some(commit) = candidate.agent_commit_sha.as_deref() {
        if !matches!(commit.len(), 40 | 64)
            || !commit
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        {
            return Err(RunError::InvalidSha256);
        }
    }
    if !candidate.budget_profile.is_object()
        || candidate
            .budget_profile
            .as_object()
            .is_none_or(|object| object.is_empty())
        || !is_sha256_hex(&candidate.budget_profile_sha256)
    {
        return Err(RunError::InvalidSha256);
    }
    if digest_json(&candidate.budget_profile)? != candidate.budget_profile_sha256 {
        return Err(RunError::BudgetManifestMismatch);
    }
    Ok(())
}

fn check_task_id(task_id: &str, task_ids: &BTreeSet<String>) -> Result<(), RunError> {
    require_nonblank(task_id)?;
    if !task_ids.contains(task_id) {
        return Err(RunError::UnknownTaskId);
    }
    Ok(())
}

fn unique_case_id(
    case_id: &str,
    observed: &mut BTreeSet<String>,
) -> Result<(), RunError> {
    require_nonblank(case_id)?;
    if !observed.insert(case_id.to_owned()) {
        return Err(RunError::DuplicateCaseId);
    }
    Ok(())
}

fn validate_evidence_order_pair(
    observation: &EvidenceOrderGold,
) -> Result<(), RunError> {
    if observation.baseline_evidence_ids.is_empty()
        || observation.baseline_evidence_ids.len() != observation.perturbed_evidence_ids.len()
        || observation.baseline_evidence_ids == observation.perturbed_evidence_ids
        || !is_sha256_hex(&observation.evidence_set_sha256)
    {
        return Err(RunError::InvalidEvidenceOrderPair);
    }

    let mut baseline = BTreeSet::new();
    for evidence_id in &observation.baseline_evidence_ids {
        require_nonblank(evidence_id)?;
        if !baseline.insert(evidence_id.clone()) {
            return Err(RunError::InvalidEvidenceOrderPair);
        }
    }

    let mut perturbed = BTreeSet::new();
    for evidence_id in &observation.perturbed_evidence_ids {
        require_nonblank(evidence_id)?;
        if !perturbed.insert(evidence_id.clone()) {
            return Err(RunError::InvalidEvidenceOrderPair);
        }
    }

    if baseline != perturbed {
        return Err(RunError::InvalidEvidenceOrderPair);
    }

    let expected_digest = digest_json(
        &serde_json::to_value(&baseline)
            .map_err(|error| RunError::InvalidJson(error.to_string()))?,
    )?;
    if expected_digest != observation.evidence_set_sha256 {
        return Err(RunError::InvalidEvidenceOrderPair);
    }
    Ok(())
}

struct ValidatedRunInput {
    task_ids: BTreeSet<String>,
    relation_gold: BTreeMap<String, RelationGold>,
    lineage_gold: BTreeMap<String, LineageGold>,
    evidence_order_gold: BTreeMap<String, EvidenceOrderGold>,
    oracle_evidence_gold: BTreeMap<String, OracleEvidenceGold>,
    correction_gold: BTreeMap<String, CorrectionGold>,
    artifact_integrity_gold: BTreeMap<(ArtifactLayer, String), (String, String)>,
}

fn validate_input(input: &RerBenchRunInput) -> Result<ValidatedRunInput, RunError> {
    if input.schema_version != RUN_SCHEMA_VERSION {
        return Err(RunError::UnsupportedSchemaVersion);
    }
    require_nonblank(&input.run_id)?;
    validate_candidate_descriptor(&input.candidate)?;
    if !input.dataset_manifest.is_object()
        || !is_sha256_hex(&input.dataset_manifest_sha256)
    {
        return Err(RunError::InvalidSha256);
    }
    if digest_json(&input.dataset_manifest)? != input.dataset_manifest_sha256 {
        return Err(RunError::DatasetManifestMismatch);
    }

    match (&input.paired_baseline, &input.paired_cost_comparison) {
        (None, Some(_)) => return Err(RunError::MissingBaselineDescriptor),
        (Some(_), None) => return Err(RunError::UnexpectedBaselineDescriptor),
        (Some(baseline), Some(comparison)) => {
            validate_candidate_descriptor(baseline)?;
            if baseline.candidate_id == input.candidate.candidate_id {
                return Err(RunError::InvalidTaskSet);
            }
            if baseline.budget_profile_sha256 != input.candidate.budget_profile_sha256
                || comparison.baseline_budget_profile_sha256 != baseline.budget_profile_sha256
                || comparison.candidate_budget_profile_sha256
                    != input.candidate.budget_profile_sha256
            {
                return Err(RunError::BudgetManifestMismatch);
            }
        }
        (None, None) => {}
    }

    let manifest_tasks = input
        .dataset_manifest
        .get("task_ids")
        .and_then(Value::as_array)
        .ok_or(RunError::DatasetManifestMismatch)?;
    let manifest_task_ids: Vec<String> = manifest_tasks
        .iter()
        .map(|value| value.as_str().map(str::to_owned).ok_or(RunError::DatasetManifestMismatch))
        .collect::<Result<_, _>>()?;
    if manifest_task_ids != input.task_ids {
        return Err(RunError::DatasetManifestMismatch);
    }
    if input.task_ids.is_empty() {
        return Err(RunError::InvalidTaskSet);
    }

    let mut task_ids = BTreeSet::new();
    for task_id in &input.task_ids {
        require_nonblank(task_id)?;
        if !task_ids.insert(task_id.clone()) {
            return Err(RunError::DuplicateTaskId);
        }
    }

    // Gold labels and expected impact sets are parsed only from the frozen
    // dataset manifest. Candidate observations contain predictions only.
    let mut relation_gold = BTreeMap::new();
    for gold in manifest_entries::<RelationGold>(&input.dataset_manifest, "relation_gold")? {
        require_nonblank(&gold.case_id)?;
        check_task_id(&gold.task_id, &task_ids)?;
        if relation_gold.insert(gold.case_id.clone(), gold).is_some() {
            return Err(RunError::InvalidGoldManifest);
        }
    }
    let mut relation_observations = BTreeMap::new();
    for observation in &input.relation_observations {
        require_nonblank(&observation.case_id)?;
        check_task_id(&observation.task_id, &task_ids)?;
        let Some(gold) = relation_gold.get(&observation.case_id) else {
            return Err(RunError::GoldObservationMismatch);
        };
        if gold.task_id != observation.task_id
            || relation_observations.insert(observation.case_id.clone(), observation).is_some()
        {
            return Err(RunError::GoldObservationMismatch);
        }
    }
    if relation_observations.keys().cloned().collect::<BTreeSet<_>>()
        != relation_gold.keys().cloned().collect()
    {
        return Err(RunError::GoldObservationMismatch);
    }

    let mut lineage_gold = BTreeMap::new();
    for gold in manifest_entries::<LineageGold>(&input.dataset_manifest, "lineage_gold")? {
        require_nonblank(&gold.case_id)?;
        check_task_id(&gold.task_id, &task_ids)?;
        if lineage_gold.insert(gold.case_id.clone(), gold).is_some() {
            return Err(RunError::InvalidGoldManifest);
        }
    }
    let mut lineage_observations = BTreeMap::new();
    for observation in &input.lineage_observations {
        check_task_id(&observation.task_id, &task_ids)?;
        let Some(gold) = lineage_gold.get(&observation.case_id) else {
            return Err(RunError::GoldObservationMismatch);
        };
        if gold.task_id != observation.task_id
            || lineage_observations.insert(observation.case_id.clone(), observation).is_some()
        {
            return Err(RunError::GoldObservationMismatch);
        }
    }
    if lineage_observations.keys().cloned().collect::<BTreeSet<_>>()
        != lineage_gold.keys().cloned().collect()
    {
        return Err(RunError::GoldObservationMismatch);
    }

    let mut evidence_order_gold = BTreeMap::new();
    for gold in manifest_entries::<EvidenceOrderGold>(
        &input.dataset_manifest,
        "evidence_order_gold",
    )? {
        require_nonblank(&gold.pair_id)?;
        check_task_id(&gold.task_id, &task_ids)?;
        validate_evidence_order_pair(&gold)?;
        if evidence_order_gold.insert(gold.pair_id.clone(), gold).is_some() {
            return Err(RunError::InvalidGoldManifest);
        }
    }
    let mut evidence_order_observations = BTreeMap::new();
    for observation in &input.evidence_order_observations {
        check_task_id(&observation.task_id, &task_ids)?;
        let Some(gold) = evidence_order_gold.get(&observation.pair_id) else {
            return Err(RunError::GoldObservationMismatch);
        };
        if gold.task_id != observation.task_id
            || evidence_order_observations
                .insert(observation.pair_id.clone(), observation)
                .is_some()
        {
            return Err(RunError::GoldObservationMismatch);
        }
    }
    if evidence_order_observations.keys().cloned().collect::<BTreeSet<_>>()
        != evidence_order_gold.keys().cloned().collect()
    {
        return Err(RunError::GoldObservationMismatch);
    }

    let mut oracle_evidence_gold = BTreeMap::new();
    for gold in manifest_entries::<OracleEvidenceGold>(
        &input.dataset_manifest,
        "oracle_evidence_gold",
    )? {
        check_task_id(&gold.task_id, &task_ids)?;
        if gold.gold_evidence_ids.is_empty()
            || gold.gold_evidence_ids.iter().any(|id| id.trim().is_empty())
            || oracle_evidence_gold.insert(gold.task_id.clone(), gold).is_some()
        {
            return Err(RunError::InvalidGoldManifest);
        }
    }
    let mut oracle_evidence_observations = BTreeMap::new();
    for observation in &input.oracle_evidence_observations {
        check_task_id(&observation.task_id, &task_ids)?;
        if observation
            .retrieved_evidence_ids
            .iter()
            .any(|id| id.trim().is_empty())
            || oracle_evidence_observations
                .insert(observation.task_id.clone(), observation)
                .is_some()
        {
            return Err(RunError::GoldObservationMismatch);
        }
    }
    if oracle_evidence_observations.keys().cloned().collect::<BTreeSet<_>>()
        != oracle_evidence_gold.keys().cloned().collect()
    {
        return Err(RunError::GoldObservationMismatch);
    }

    let mut correction_gold = BTreeMap::new();
    for gold in manifest_entries::<CorrectionGold>(
        &input.dataset_manifest,
        "correction_gold",
    )? {
        require_nonblank(&gold.case_id)?;
        check_task_id(&gold.task_id, &task_ids)?;
        let expected = ExpectedImpact {
            must_invalidate: gold.must_invalidate.clone(),
            must_preserve: gold.must_preserve.clone(),
        };
        if score_correction_impact(&expected, &BTreeSet::new()).is_err()
            || correction_gold.insert(gold.case_id.clone(), gold).is_some()
        {
            return Err(RunError::InvalidGoldManifest);
        }
    }
    let mut correction_observations = BTreeMap::new();
    for observation in &input.correction_observations {
        check_task_id(&observation.task_id, &task_ids)?;
        let Some(gold) = correction_gold.get(&observation.case_id) else {
            return Err(RunError::GoldObservationMismatch);
        };
        if gold.task_id != observation.task_id
            || correction_observations
                .insert(observation.case_id.clone(), observation)
                .is_some()
        {
            return Err(RunError::GoldObservationMismatch);
        }
    }
    if correction_observations.keys().cloned().collect::<BTreeSet<_>>()
        != correction_gold.keys().cloned().collect()
    {
        return Err(RunError::GoldObservationMismatch);
    }

    let gold_artifacts_value = input
        .dataset_manifest
        .get("artifact_integrity_gold")
        .cloned()
        .unwrap_or_else(|| Value::Array(Vec::new()));
    let gold_artifacts: Vec<ArtifactIntegrityGold> =
        serde_json::from_value(gold_artifacts_value)
            .map_err(|_| RunError::InvalidArtifactIntegrityObservation)?;
    let mut gold_integrity: BTreeMap<(ArtifactLayer, String), (String, String)> =
        BTreeMap::new();
    for gold in gold_artifacts {
        require_nonblank(&gold.case_id)?;
        check_task_id(&gold.task_id, &task_ids)?;
        if !is_sha256_hex(&gold.expected_sha256)
            || gold_integrity
                .insert(
                    (gold.artifact_layer, gold.case_id.clone()),
                    (gold.task_id, gold.expected_sha256),
                )
                .is_some()
        {
            return Err(RunError::InvalidArtifactIntegrityObservation);
        }
    }

    let mut integrity_ids: BTreeMap<ArtifactLayer, BTreeSet<String>> = BTreeMap::new();
    let mut observed_integrity_keys = BTreeSet::new();
    for observation in &input.artifact_integrity_observations {
        unique_case_id(
            &observation.case_id,
            integrity_ids.entry(observation.artifact_layer).or_default(),
        )?;
        check_task_id(&observation.task_id, &task_ids)?;
        let key = (observation.artifact_layer, observation.case_id.clone());
        let Some((gold_task_id, gold_sha256)) = gold_integrity.get(&key) else {
            return Err(RunError::InvalidArtifactIntegrityObservation);
        };
        if gold_task_id != &observation.task_id || !is_sha256_hex(gold_sha256) {
            return Err(RunError::InvalidArtifactIntegrityObservation);
        }
        decode_hex_bytes(&observation.observed_bytes_hex)?;
        observed_integrity_keys.insert(key);
    }
    let expected_integrity_keys: BTreeSet<_> = gold_integrity.keys().cloned().collect();
    if observed_integrity_keys != expected_integrity_keys {
        return Err(RunError::InvalidArtifactIntegrityObservation);
    }

    if let Some(comparison) = &input.paired_cost_comparison {
        comparison.validate()?;
        if comparison.baseline_task_ids != task_ids
            || comparison.candidate_task_ids != task_ids
        {
            return Err(RunError::InvalidTaskSet);
        }
    }

    if relation_gold.is_empty()
        && lineage_gold.is_empty()
        && evidence_order_gold.is_empty()
        && oracle_evidence_gold.is_empty()
        && correction_gold.is_empty()
        && gold_integrity.is_empty()
        && input.paired_cost_comparison.is_none()
    {
        return Err(RunError::NoScoredTracks);
    }

    Ok(ValidatedRunInput {
        task_ids,
        relation_gold,
        lineage_gold,
        evidence_order_gold,
        oracle_evidence_gold,
        correction_gold,
        artifact_integrity_gold: gold_integrity,
    })
}

/// Parse, validate, score and produce a deterministic report/receipt from exact
/// submission JSON bytes. No network or candidate execution is performed.
pub fn evaluate_run(input_bytes: &[u8]) -> Result<ScoreArtifact, RunError> {
    evaluate_run_inner(input_bytes, None)
}

/// Score only when the run's dataset manifest matches an out-of-band
/// benchmark-owner digest. The digest must be pinned separately from the run
/// file (for example in a reviewed benchmark release/configuration).
pub fn evaluate_run_with_trusted_manifest(
    input_bytes: &[u8],
    trusted_manifest_sha256: &str,
) -> Result<ScoreArtifact, RunError> {
    if !is_sha256_hex(trusted_manifest_sha256) {
        return Err(RunError::InvalidSha256);
    }
    evaluate_run_inner(input_bytes, Some(trusted_manifest_sha256))
}

fn evaluate_run_inner(
    input_bytes: &[u8],
    trusted_manifest_sha256: Option<&str>,
) -> Result<ScoreArtifact, RunError> {
    let input: RerBenchRunInput = serde_json::from_slice(input_bytes)
        .map_err(|error| RunError::InvalidJson(error.to_string()))?;
    let validated = validate_input(&input)?;
    let task_ids = validated.task_ids;
    let relation_gold = validated.relation_gold;
    let lineage_gold = validated.lineage_gold;
    let evidence_order_gold = validated.evidence_order_gold;
    let oracle_evidence_gold = validated.oracle_evidence_gold;
    let correction_gold = validated.correction_gold;
    let artifact_integrity_gold = validated.artifact_integrity_gold;
    if trusted_manifest_sha256.is_some_and(|trusted| trusted != input.dataset_manifest_sha256) {
        return Err(RunError::TrustedManifestMismatch);
    }
    let dataset_manifest_trust = if trusted_manifest_sha256.is_some() {
        DatasetManifestTrust::ExternallyPinned
    } else {
        DatasetManifestTrust::SelfConsistentOnly
    };

    let relation = if input.relation_observations.is_empty() {
        None
    } else {
        let mut matrix = RelationConfusionMatrix::default();
        for observation in &input.relation_observations {
            let gold = relation_gold
                .get(&observation.case_id)
                .ok_or(RunError::GoldObservationMismatch)?;
            matrix.record(gold.expected, observation.predicted)?;
        }
        let mut per_class = BTreeMap::new();
        for relation in EVALUATED_RELATIONS {
            per_class.insert(relation, matrix.class_score(relation)?);
        }
        Some(RelationTrackReport {
            observation_count: matrix.total,
            macro_f1: matrix.macro_f1(),
            false_support_promotions: matrix.false_support_promotions()?,
            unsupported_promotions: matrix.unsupported_promotions()?,
            coverage: matrix.coverage(),
            selective_risk: matrix.selective_risk(),
            confusion_matrix: matrix,
            per_class,
        })
    };

    let lineage = if input.lineage_observations.is_empty() {
        None
    } else {
        let mut scorecard = LineageIndependenceScorecard::default();
        for observation in &input.lineage_observations {
            let gold = lineage_gold
                .get(&observation.case_id)
                .ok_or(RunError::GoldObservationMismatch)?;
            scorecard.record_case(
                observation.case_id.clone(),
                gold.gold_status,
                observation.candidate_claimed_independent,
            )?;
        }
        scorecard.validate()?;
        Some(LineageTrackReport {
            precision: scorecard.precision(),
            recall: scorecard.recall(),
            false_independence_rate: scorecard.false_independence_rate(),
            unknown_promotion_rate: scorecard.unknown_promotion_rate(),
            scorecard,
        })
    };

    let evidence_order = if input.evidence_order_observations.is_empty() {
        None
    } else {
        let mut audit = PerturbationRobustness::default();
        for observation in &input.evidence_order_observations {
            if !evidence_order_gold.contains_key(&observation.pair_id) {
                return Err(RunError::GoldObservationMismatch);
            }
            audit.record_pair(
                observation.pair_id.clone(),
                observation.baseline,
                observation.perturbed,
            )?;
        }
        audit.validate()?;
        Some(EvidenceOrderTrackReport {
            flip_rate: audit.flip_rate(),
            audit,
        })
    };

    let oracle_evidence = if input.oracle_evidence_observations.is_empty() {
        None
    } else {
        let mut decomposition = OracleEvidenceDecomposition::default();
        for observation in &input.oracle_evidence_observations {
            let gold = oracle_evidence_gold
                .get(&observation.task_id)
                .ok_or(RunError::GoldObservationMismatch)?;
            decomposition.record_task(OracleEvidenceTask {
                task_id: observation.task_id.clone(),
                gold_evidence_ids: gold.gold_evidence_ids.clone(),
                retrieved_evidence_ids: observation.retrieved_evidence_ids.clone(),
                expected_relation: gold.expected_relation,
                retrieved_relation: observation.retrieved_relation,
                oracle_relation: observation.oracle_relation,
            })?;
        }
        decomposition.validate()?;
        Some(OracleEvidenceTrackReport {
            evidence_precision: decomposition.evidence_precision(),
            evidence_recall: decomposition.evidence_recall(),
            retrieved_relation_accuracy: decomposition.retrieved_relation_accuracy(),
            oracle_relation_accuracy: decomposition.oracle_relation_accuracy(),
            oracle_accuracy_gain: decomposition.oracle_accuracy_gain(),
            decomposition,
        })
    };

    let mut artifact_integrity: BTreeMap<ArtifactLayer, ArtifactIntegrityScorecard> =
        BTreeMap::new();
    for observation in &input.artifact_integrity_observations {
        let key = (observation.artifact_layer, observation.case_id.clone());
        let Some((_, expected_sha256)) = artifact_integrity_gold.get(&key) else {
            return Err(RunError::InvalidArtifactIntegrityObservation);
        };
        let observed_bytes = decode_hex_bytes(&observation.observed_bytes_hex)?;
        let actual_bytes_match_expected = sha256_hex(&observed_bytes) == *expected_sha256;
        artifact_integrity
            .entry(observation.artifact_layer)
            .or_default()
            .record_case(
                observation.case_id.clone(),
                actual_bytes_match_expected,
                observation.candidate_claimed_integrity_valid,
            )?;
    }
    for scorecard in artifact_integrity.values() {
        scorecard.validate()?;
    }

    let mut corrections = BTreeMap::new();
    for observation in &input.correction_observations {
        let gold = correction_gold
            .get(&observation.case_id)
            .ok_or(RunError::GoldObservationMismatch)?;
        let expected = ExpectedImpact {
            must_invalidate: gold.must_invalidate.clone(),
            must_preserve: gold.must_preserve.clone(),
        };
        let score = score_correction_impact(&expected, &observation.observed_invalidated)?;
        corrections.insert(observation.case_id.clone(), score);
    }

    let cost_efficiency = input.paired_cost_comparison.map(|comparison| {
        CostEfficiencyTrackReport {
            baseline_cost_per_verified_correct: comparison
                .baseline_cost_per_verified_correct(),
            candidate_cost_per_verified_correct: comparison
                .candidate_cost_per_verified_correct(),
            savings_fraction: comparison.savings_fraction(),
            candidate_quality_noninferior: comparison.candidate_quality_noninferior(),
            qualifies_for_25pct_saving: comparison.qualifies_for_25pct_saving(),
            comparison,
        }
    });

    let budget_profile_sha256 = input.candidate.budget_profile_sha256.clone();
    let report = RunScoreReport {
        schema_version: SCORE_SCHEMA_VERSION.to_owned(),
        run_id: input.run_id,
        candidate: input.candidate,
        paired_baseline: input.paired_baseline,
        input_sha256: sha256_hex(input_bytes),
        dataset_manifest_sha256: input.dataset_manifest_sha256,
        dataset_manifest_trust,
        budget_profile_sha256,
        task_count: task_ids.len() as u64,
        relation,
        lineage,
        evidence_order,
        oracle_evidence,
        corrections,
        artifact_integrity,
        cost_efficiency,
    };
    let report_bytes = serde_json::to_vec(&report)
        .map_err(|error| RunError::InvalidJson(error.to_string()))?;

    Ok(ScoreArtifact {
        schema_version: SCORE_SCHEMA_VERSION.to_owned(),
        report_sha256: sha256_hex(&report_bytes),
        report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example_input() -> RerBenchRunInput {
        let task_ids = vec!["task-1".to_owned(), "task-2".to_owned()];
        let dataset_manifest = serde_json::json!({
            "dataset_id": "synthetic-rer-fixture",
            "version": "0.2",
            "split": "public-synthetic",
            "task_ids": task_ids,
            "relation_gold": [
                {"case_id": "rel-1", "task_id": "task-1", "expected": "SUPPORTS"},
                {"case_id": "rel-2", "task_id": "task-2", "expected": "UNCLASSIFIED"}
            ],
            "lineage_gold": [
                {"case_id": "lin-1", "task_id": "task-1", "gold_status": "UNKNOWN"}
            ],
            "evidence_order_gold": [
                {
                    "pair_id": "order-1",
                    "task_id": "task-2",
                    "baseline_evidence_ids": ["source-a", "source-b", "source-c"],
                    "perturbed_evidence_ids": ["source-c", "source-b", "source-a"],
                    "evidence_set_sha256": "ed282a1c2363b3a702f268e0be4869ebccaa09e2aba99a81d17fcbc4ec6657ea"
                }
            ],
            "oracle_evidence_gold": [
                {
                    "task_id": "task-1",
                    "gold_evidence_ids": ["source-a"],
                    "expected_relation": "SUPPORTS"
                }
            ],
            "correction_gold": [
                {
                    "case_id": "corr-1",
                    "task_id": "task-2",
                    "must_invalidate": ["claim-a"],
                    "must_preserve": ["claim-b"]
                }
            ],
            "artifact_integrity_gold": [
                {
                    "case_id": "raw-response-1",
                    "task_id": "task-1",
                    "artifact_layer": "RAW_CAPTURE",
                    "expected_sha256": "e1a539f512d3a8020159eb96e4eb54eaa2d26aa62814a338c05c3f5b5d649226"
                },
                {
                    "case_id": "normalized-text-1",
                    "task_id": "task-1",
                    "artifact_layer": "NORMALIZED_TEXT",
                    "expected_sha256": "ea293a3aae29c154adee6f97bd66c25dbfdeedef98566ed92b76862388f09b23"
                }
            ]
        });
        let budget_profile = serde_json::json!({
            "max_wall_time_ms": 10_000,
            "max_tool_calls": 8,
            "max_tokens": 16_000,
            "max_cost_microusd": 500_000
        });
        let dataset_manifest_sha256 = digest_json(&dataset_manifest).unwrap();
        let budget_profile_sha256 = digest_json(&budget_profile).unwrap();

        RerBenchRunInput {
            schema_version: RUN_SCHEMA_VERSION.to_owned(),
            run_id: "run-synthetic-001".to_owned(),
            candidate: CandidateDescriptor {
                candidate_id: "candidate-test".to_owned(),
                agent_version: "0.1-test".to_owned(),
                model_id: "model-fixture".to_owned(),
                model_version: "model-fixture-1".to_owned(),
                harness_version: "rer-harness-0.1".to_owned(),
                agent_commit_sha: None,
                budget_profile,
                budget_profile_sha256,
            },
            dataset_manifest,
            dataset_manifest_sha256,
            task_ids: vec!["task-1".to_owned(), "task-2".to_owned()],
            relation_observations: vec![
                RelationObservation {
                    case_id: "rel-1".to_owned(),
                    task_id: "task-1".to_owned(),
                    predicted: ClaimRelationState::Supports,
                },
                RelationObservation {
                    case_id: "rel-2".to_owned(),
                    task_id: "task-2".to_owned(),
                    predicted: ClaimRelationState::Supports,
                },
            ],
            lineage_observations: vec![LineageObservation {
                case_id: "lin-1".to_owned(),
                task_id: "task-1".to_owned(),
                candidate_claimed_independent: true,
            }],
            evidence_order_observations: vec![EvidenceOrderObservation {
                pair_id: "order-1".to_owned(),
                task_id: "task-2".to_owned(),
                baseline: ClaimRelationState::Supports,
                perturbed: ClaimRelationState::Refutes,
            }],
            oracle_evidence_observations: vec![OracleEvidenceObservation {
                task_id: "task-1".to_owned(),
                retrieved_evidence_ids: BTreeSet::from(["source-a".to_owned()]),
                retrieved_relation: ClaimRelationState::Supports,
                oracle_relation: ClaimRelationState::Supports,
            }],
            correction_observations: vec![CorrectionObservation {
                case_id: "corr-1".to_owned(),
                task_id: "task-2".to_owned(),
                observed_invalidated: BTreeSet::from(["claim-a".to_owned()]),
            }],
            artifact_integrity_observations: vec![
                ArtifactIntegrityObservation {
                    case_id: "raw-response-1".to_owned(),
                    task_id: "task-1".to_owned(),
                    artifact_layer: ArtifactLayer::RawCapture,
                    observed_bytes_hex: "<html><body><p>Source record.</p></body></html>"
                        .as_bytes()
                        .iter()
                        .map(|byte| format!("{byte:02x}"))
                        .collect(),
                    candidate_claimed_integrity_valid: true,
                },
                ArtifactIntegrityObservation {
                    case_id: "normalized-text-1".to_owned(),
                    task_id: "task-1".to_owned(),
                    artifact_layer: ArtifactLayer::NormalizedText,
                    observed_bytes_hex: "Source record!"
                        .as_bytes()
                        .iter()
                        .map(|byte| format!("{byte:02x}"))
                        .collect(),
                    candidate_claimed_integrity_valid: true,
                },
            ],
            paired_baseline: None,
            paired_cost_comparison: None,
        }
    }

    #[test]
    fn scoring_emits_deterministic_machine_readable_receipt() {
        let input = serde_json::to_vec(&example_input()).unwrap();
        let first = evaluate_run(&input).unwrap();
        let second = evaluate_run(&input).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.report.input_sha256, sha256_hex(&input));
        let report_bytes = serde_json::to_vec(&first.report).unwrap();
        assert_eq!(first.report_sha256, sha256_hex(&report_bytes));
        assert_eq!(
            first.report.relation.as_ref().unwrap().false_support_promotions,
            1
        );
        assert_eq!(
            first
                .report
                .lineage
                .as_ref()
                .unwrap()
                .unknown_promotion_rate,
            Some(1.0)
        );
        assert_eq!(
            first.report.evidence_order.as_ref().unwrap().flip_rate,
            Some(1.0)
        );
        assert!(
            first
                .report
                .corrections
                .get("corr-1")
                .unwrap()
                .exact
        );
    }

    #[test]
    fn trusted_manifest_pin_is_external_to_the_run_file() {
        let input = serde_json::to_vec(&example_input()).unwrap();
        let digest = serde_json::to_value(example_input()).unwrap()["dataset_manifest_sha256"]
            .as_str()
            .unwrap()
            .to_owned();
        let score = evaluate_run_with_trusted_manifest(&input, &digest).unwrap();
        assert_eq!(
            score.report.dataset_manifest_trust,
            DatasetManifestTrust::ExternallyPinned
        );
        assert_eq!(
            evaluate_run(&input).unwrap().report.dataset_manifest_trust,
            DatasetManifestTrust::SelfConsistentOnly
        );
        assert_eq!(
            evaluate_run_with_trusted_manifest(&input, &"0".repeat(64)),
            Err(RunError::TrustedManifestMismatch)
        );
        assert_eq!(
            evaluate_run_with_trusted_manifest(&input, "not-a-sha256"),
            Err(RunError::InvalidSha256)
        );
    }

    #[test]
    fn dataset_manifest_and_budget_profile_hashes_are_recomputed() {
        let mut input = example_input();
        input.dataset_manifest_sha256 = "0".repeat(64);
        let bytes = serde_json::to_vec(&input).unwrap();
        assert_eq!(
            evaluate_run(&bytes),
            Err(RunError::DatasetManifestMismatch)
        );

        let mut input = example_input();
        input.candidate.budget_profile_sha256 = "0".repeat(64);
        let bytes = serde_json::to_vec(&input).unwrap();
        assert_eq!(
            evaluate_run(&bytes),
            Err(RunError::BudgetManifestMismatch)
        );
    }

    #[test]
    fn candidate_cannot_supply_its_own_relation_gold_or_omit_gold_cases() {
        let mut value = serde_json::to_value(example_input()).unwrap();
        value["relation_observations"][0]["expected"] = serde_json::Value::String("REFUTES".into());
        let bytes = serde_json::to_vec(&value).unwrap();
        assert!(matches!(evaluate_run(&bytes), Err(RunError::InvalidJson(_))));

        let mut input = example_input();
        input.relation_observations.pop();
        let bytes = serde_json::to_vec(&input).unwrap();
        assert_eq!(
            evaluate_run(&bytes),
            Err(RunError::GoldObservationMismatch)
        );
    }

    #[test]
    fn task_ids_must_be_unique_and_match_the_frozen_manifest() {
        let mut input = example_input();
        input.task_ids.push("task-1".to_owned());
        let bytes = serde_json::to_vec(&input).unwrap();
        assert_eq!(evaluate_run(&bytes), Err(RunError::DuplicateTaskId));

        let mut input = example_input();
        input.task_ids[1] = "task-other".to_owned();
        let bytes = serde_json::to_vec(&input).unwrap();
        assert_eq!(evaluate_run(&bytes), Err(RunError::DatasetManifestMismatch));
    }

    #[test]
    fn artifact_hex_decoder_preserves_non_utf8_raw_bytes_and_rejects_uppercase() {
        assert_eq!(
            decode_hex_bytes("00ff80"),
            Ok(vec![0x00, 0xff, 0x80])
        );
        assert_eq!(
            decode_hex_bytes("00FF80"),
            Err(RunError::InvalidArtifactIntegrityObservation)
        );
    }

    #[test]
    fn artifact_integrity_rejects_malformed_hex_observations() {
        let mut input = example_input();
        input.artifact_integrity_observations[0].observed_bytes_hex = "abc".to_owned();
        let bytes = serde_json::to_vec(&input).unwrap();
        assert_eq!(
            evaluate_run(&bytes),
            Err(RunError::InvalidArtifactIntegrityObservation)
        );

        let mut input = example_input();
        input.artifact_integrity_observations[0].observed_bytes_hex = "GG".to_owned();
        let bytes = serde_json::to_vec(&input).unwrap();
        assert_eq!(
            evaluate_run(&bytes),
            Err(RunError::InvalidArtifactIntegrityObservation)
        );
    }

    #[test]
    fn artifact_integrity_rejects_invalid_manifest_gold_and_duplicate_layer_cases() {
        let mut input = example_input();
        input.dataset_manifest["artifact_integrity_gold"][0]["expected_sha256"] =
            serde_json::Value::String("x".repeat(64));
        input.dataset_manifest_sha256 = digest_json(&input.dataset_manifest).unwrap();
        let bytes = serde_json::to_vec(&input).unwrap();
        assert_eq!(
            evaluate_run(&bytes),
            Err(RunError::InvalidArtifactIntegrityObservation)
        );

        let mut input = example_input();
        let duplicate = input.artifact_integrity_observations[0].clone();
        input.artifact_integrity_observations.push(duplicate);
        let bytes = serde_json::to_vec(&input).unwrap();
        assert_eq!(evaluate_run(&bytes), Err(RunError::DuplicateCaseId));
    }

    #[test]
    fn evidence_order_gold_requires_same_unique_set_in_a_different_order() {
        let mut input = example_input();
        input.dataset_manifest["evidence_order_gold"][0]["perturbed_evidence_ids"] =
            serde_json::json!(["source-a", "source-c", "source-b"]);
        input.dataset_manifest_sha256 = digest_json(&input.dataset_manifest).unwrap();
        let bytes = serde_json::to_vec(&input).unwrap();
        assert!(evaluate_run(&bytes).is_ok());

        let mut input = example_input();
        input.dataset_manifest["evidence_order_gold"][0]["perturbed_evidence_ids"] =
            serde_json::json!(["source-a", "source-b", "source-x"]);
        input.dataset_manifest_sha256 = digest_json(&input.dataset_manifest).unwrap();
        let bytes = serde_json::to_vec(&input).unwrap();
        assert_eq!(
            evaluate_run(&bytes),
            Err(RunError::InvalidGoldManifest)
        );

        let mut input = example_input();
        input.dataset_manifest["evidence_order_gold"][0]["perturbed_evidence_ids"] =
            serde_json::json!(["source-a", "source-a", "source-c"]);
        input.dataset_manifest_sha256 = digest_json(&input.dataset_manifest).unwrap();
        let bytes = serde_json::to_vec(&input).unwrap();
        assert_eq!(
            evaluate_run(&bytes),
            Err(RunError::InvalidGoldManifest)
        );
    }

    #[test]
    fn observations_cannot_reference_tasks_outside_the_frozen_dataset() {
        let mut input = example_input();
        input.relation_observations[0].task_id = "task-outside".to_owned();
        let bytes = serde_json::to_vec(&input).unwrap();
        assert_eq!(evaluate_run(&bytes), Err(RunError::UnknownTaskId));
    }

    #[test]
    fn paired_cost_track_uses_exact_tasks_and_the_run_budget_profile() {
        let mut input = example_input();
        let task_ids = BTreeSet::from(["task-1".to_owned(), "task-2".to_owned()]);
        let budget_hash = input.candidate.budget_profile_sha256.clone();
        let mut baseline = input.candidate.clone();
        baseline.candidate_id = "baseline-test".to_owned();
        baseline.agent_version = "baseline-0.1".to_owned();
        baseline.model_id = "baseline-model".to_owned();
        baseline.model_version = "baseline-model-1".to_owned();
        input.paired_baseline = Some(baseline);
        input.paired_cost_comparison = Some(CostEfficiencyComparison {
            matched_task_count: 2,
            baseline_task_ids: task_ids.clone(),
            candidate_task_ids: task_ids,
            baseline_budget_profile_sha256: budget_hash.clone(),
            candidate_budget_profile_sha256: budget_hash,
            baseline_verified_correct_task_ids: BTreeSet::from(["task-1".to_owned()]),
            candidate_verified_correct_task_ids: BTreeSet::from(["task-1".to_owned()]),
            baseline_total_cost_microusd: 1_000_000,
            candidate_total_cost_microusd: 750_000,
            baseline_verified_correct: 1,
            candidate_verified_correct: 1,
        });

        let bytes = serde_json::to_vec(&input).unwrap();
        let score = evaluate_run(&bytes).unwrap();
        let cost = score.report.cost_efficiency.as_ref().unwrap();
        assert!(cost.candidate_quality_noninferior);
        assert!(cost.qualifies_for_25pct_saving);
        assert_eq!(cost.savings_fraction, Some(0.25));

        let mut missing_baseline = input.clone();
        missing_baseline.paired_baseline = None;
        let bytes = serde_json::to_vec(&missing_baseline).unwrap();
        assert_eq!(
            evaluate_run(&bytes),
            Err(RunError::MissingBaselineDescriptor)
        );

        let mut unexpected_baseline = input.clone();
        unexpected_baseline.paired_cost_comparison = None;
        let bytes = serde_json::to_vec(&unexpected_baseline).unwrap();
        assert_eq!(
            evaluate_run(&bytes),
            Err(RunError::UnexpectedBaselineDescriptor)
        );

        let mut mismatched = input;
        let other_budget_hash = "a".repeat(64);
        let cost = mismatched.paired_cost_comparison.as_mut().unwrap();
        cost.baseline_budget_profile_sha256 = other_budget_hash.clone();
        cost.candidate_budget_profile_sha256 = other_budget_hash;
        let bytes = serde_json::to_vec(&mismatched).unwrap();
        assert_eq!(
            evaluate_run(&bytes),
            Err(RunError::BudgetManifestMismatch)
        );
    }

    #[test]
    fn checked_in_synthetic_run_example_scores_end_to_end() {
        let input = include_bytes!("../examples/rer-bench-run-synthetic-v0.2.json");
        let score = evaluate_run_with_trusted_manifest(
            input,
            "1b1b9101c2f906a5ba34713ecfbccb66842a0ad45297f14e83011173a51a6d58",
        )
        .unwrap();

        assert_eq!(
            score.report.dataset_manifest_trust,
            DatasetManifestTrust::ExternallyPinned
        );
        assert_eq!(score.report.task_count, 2);
        assert_eq!(
            score.report.candidate.candidate_id,
            "synthetic-candidate"
        );
        assert_eq!(
            score
                .report
                .paired_baseline
                .as_ref()
                .unwrap()
                .candidate_id,
            "synthetic-baseline"
        );
        assert_eq!(
            score.report.relation.as_ref().unwrap().false_support_promotions,
            1
        );
        assert_eq!(
            score
                .report
                .lineage
                .as_ref()
                .unwrap()
                .unknown_promotion_rate,
            Some(1.0)
        );
        assert_eq!(
            score.report.evidence_order.as_ref().unwrap().flip_rate,
            Some(1.0)
        );
        assert!(
            score.report.corrections.get("correction-1").unwrap().exact
        );
        let raw_integrity = score
            .report
            .artifact_integrity
            .get(&ArtifactLayer::RawCapture)
            .unwrap();
        assert_eq!(raw_integrity.true_clean, 1);
        assert_eq!(raw_integrity.false_acceptance_rate(), None);
        let normalized_integrity = score
            .report
            .artifact_integrity
            .get(&ArtifactLayer::NormalizedText)
            .unwrap();
        assert_eq!(normalized_integrity.false_clean, 1);
        assert_eq!(normalized_integrity.false_acceptance_rate(), Some(1.0));
        assert_eq!(normalized_integrity.mutation_detection_rate(), Some(0.0));
        assert!(
            score
                .report
                .cost_efficiency
                .as_ref()
                .unwrap()
                .qualifies_for_25pct_saving
        );
        assert_eq!(
            score.report.dataset_manifest_sha256,
            "5bfb85e672754369d14324cdbe6f0ad2173aa3ade0c139179adcf2976081d38e"
        );
    }

    #[test]
    fn run_schema_file_is_valid_json_and_matches_the_runtime_version() {
        let schema: Value = serde_json::from_str(include_str!(
            "../schemas/rer-bench-run-v0.1.schema.json"
        ))
        .unwrap();
        assert_eq!(
            schema["properties"]["schema_version"]["const"],
            RUN_SCHEMA_VERSION
        );
        assert_eq!(
            schema["properties"]["candidate"]["$ref"],
            "#/$defs/candidate"
        );
        assert_eq!(
            schema["properties"]["paired_baseline"]["oneOf"][1]["$ref"],
            "#/$defs/candidate"
        );
    }

    #[test]
    fn unknown_json_fields_are_rejected() {
        let mut value = serde_json::to_value(example_input()).unwrap();
        value["unexpected"] = Value::Bool(true);
        let bytes = serde_json::to_vec(&value).unwrap();
        assert!(matches!(
            evaluate_run(&bytes),
            Err(RunError::InvalidJson(_))
        ));
    }
}
