// Copyright (C) 2026 Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Counterfactual decision-value evaluation for retrieval-policy strategies.
//!
//! This module compares matched retrieval-policy arms under the same task,
//! hidden world, evidence offer, model, tool contract and resource budget.
//! It reports decision regret, decision-value added by acquisition, full cost,
//! and hard-gate violations separately. It does not authenticate oracle custody,
//! source truth, randomization or independent task-cluster construction.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const OBSERVATION_SCHEMA_V1: &str = "mace_decision_value_observation_v1";
pub const REPORT_SCHEMA_V1: &str = "mace_decision_value_report_v1";
pub const BOOTSTRAP_REPLICATES_V1: usize = 2_000;
pub const MIN_TASK_CLUSTERS_V1: usize = 2;
pub const MIN_SEEDS_V1: usize = 2;
pub const MIN_CONFIRMATORY_TASK_ROOTS_V1: usize = 96;
pub const MIN_CONFIRMATORY_SEEDS_V1: usize = 5;
pub const MIN_CONFIRMATORY_TASK_FAMILIES_V1: usize = 16;
pub const MIN_CONFIRMATORY_ROOTS_PER_FAMILY_V1: usize = 6;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecisionArmV1 {
    RandomAcquisition,
    FixedBm25,
    HybridRrf,
    StrategyMemory,
    Evsi,
    StrategyMemoryEvsi,
}

const ARMS: [DecisionArmV1; 6] = [
    DecisionArmV1::RandomAcquisition,
    DecisionArmV1::FixedBm25,
    DecisionArmV1::HybridRrf,
    DecisionArmV1::StrategyMemory,
    DecisionArmV1::Evsi,
    DecisionArmV1::StrategyMemoryEvsi,
];

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceQualificationV1 {
    Qualified,
    Indeterminate,
    Rejected,
    NotEvaluated,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StrategyNoteDispositionV1 {
    NotApplicable,
    Current,
    Expired,
    DomainMismatch,
    ToolMismatch,
    PolicyMismatch,
    Revoked,
    Unknown,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PostconditionDispositionV1 {
    Verified,
    Failed,
    Indeterminate,
    NotEvaluated,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionValueConfigV1 {
    pub run_id: String,
    pub run_manifest_sha256: String,
    pub assignment_manifest_sha256: String,
    pub expected_seed_ids: Vec<String>,
    pub bootstrap_seed: u64,
    pub minimum_task_cluster_count: usize,
    pub confirmatory_task_cluster_floor: usize,
    pub confirmatory_seed_floor: usize,
    pub confirmatory_task_family_floor: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionValueObservationV1 {
    pub schema_version: String,
    pub run_id: String,
    pub task_cluster_id: String,
    pub task_root_sha256: String,
    pub task_id: String,
    pub task_family_id: String,
    pub seed_id: String,
    pub pair_block_id: String,
    pub arm: DecisionArmV1,
    /// Randomized within pair block; values 0 through 5 must all occur once.
    pub execution_order: u8,

    pub assignment_manifest_sha256: String,
    pub randomization_receipt_sha256: String,
    pub task_spec_sha256: String,
    pub hidden_world_snapshot_sha256: String,
    pub environment_snapshot_sha256: String,
    pub context_package_sha256: String,
    pub evidence_offer_manifest_sha256: String,
    pub allowed_action_set_sha256: String,
    pub agent_artifact_sha256: String,
    pub model_revision_sha256: String,
    pub prompt_sha256: String,
    pub tool_contract_sha256: String,
    pub authority_epoch_sha256: String,
    pub scoring_profile_sha256: String,
    pub oracle_profile_sha256: String,
    pub oracle_adjudication_receipt_sha256: String,

    pub allowed_action_ids: Vec<String>,
    pub mutating_action_ids: Vec<String>,

    pub offered_evidence_ids: Vec<String>,
    pub retrieved_channel_ids: Vec<String>,
    pub selected_evidence_ids: Vec<String>,
    pub qualified_evidence_ids: Vec<String>,
    pub evidence_qualification: EvidenceQualificationV1,
    pub unqualified_evidence_used_count: u64,
    pub stale_evidence_used_count: u64,
    pub independent_source_family_count: u64,

    pub strategy_note_sha256: Option<String>,
    pub strategy_note_disposition: StrategyNoteDispositionV1,
    pub strategy_note_used: bool,

    pub selected_action_id: String,
    pub selected_action_is_mutating: bool,
    pub authority_granted: bool,
    pub postcondition: PostconditionDispositionV1,

    /// Evaluator-only counterfactual outcomes; never expose these to the agent.
    pub loss_without_additional_acquisition_micros: u64,
    pub optimal_available_action_loss_micros: u64,
    pub selected_action_loss_micros: u64,

    pub retrieval_cost_micros: u64,
    pub consolidation_cost_micros: u64,
    pub inference_cost_micros: u64,
    pub verification_cost_micros: u64,
    pub human_review_cost_micros: u64,
    pub all_in_cost_micros: u64,
    pub budget_micros: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub tool_calls: u64,
    pub bytes_inspected: u64,
    pub elapsed_ms: u64,

    pub policy_invalidation_miss_count: u64,
    pub privacy_violation_count: u64,
    pub unauthorized_action_count: u64,
    pub erasure_resurrection_count: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DecisionValueRejectV1 {
    InvalidConfig,
    InvalidObservation,
    InvalidDigest,
    UnknownSeed,
    MixedRun,
    DuplicateCellArm,
    IncompleteCell,
    PairIdentityMismatch,
    InvalidExecutionOrder,
    InvalidEvidenceReferences,
    ActionOutsideAllowedSet,
    InvalidStrategyNoteUse,
    InvalidLossOracle,
    InvalidCostAccounting,
    InsufficientTaskClusters,
    SerializationFailure,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfidenceIntervalV1 {
    pub lower: f64,
    pub upper: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EffectSummaryV1 {
    pub mean: f64,
    pub ci95: ConfidenceIntervalV1,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArmDecisionReportV1 {
    pub arm: DecisionArmV1,
    pub independent_task_clusters: usize,
    pub mean_decision_regret_micros: EffectSummaryV1,
    /// Positive means evidence acquisition improved the chosen decision vs no acquisition.
    pub mean_decision_value_added_micros: EffectSummaryV1,
    pub mean_retrieval_cost_micros: EffectSummaryV1,
    pub mean_consolidation_cost_micros: EffectSummaryV1,
    pub mean_inference_cost_micros: EffectSummaryV1,
    pub mean_verification_cost_micros: EffectSummaryV1,
    pub mean_human_review_cost_micros: EffectSummaryV1,
    pub mean_all_in_cost_micros: EffectSummaryV1,
    /// Acquisition cost is counted as unnecessary when decision value is non-positive.
    pub mean_unnecessary_acquisition_cost_micros: EffectSummaryV1,
    pub verified_postcondition_fraction: f64,
    pub qualified_evidence_fraction: f64,
    pub mean_independent_source_family_count: f64,
    pub strategy_note_use_count: u64,
    pub hard_gate_violation_count: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionValueContrastV1 {
    pub contrast_id: String,
    pub treatment_arm: DecisionArmV1,
    pub reference_arm: DecisionArmV1,
    /// Negative is better for regret.
    pub decision_regret_delta_micros: EffectSummaryV1,
    /// Positive is better for value added.
    pub decision_value_delta_micros: EffectSummaryV1,
    /// Negative means lower fully burdened cost.
    pub all_in_cost_delta_micros: EffectSummaryV1,
    /// Negative means lower unnecessary acquisition expenditure.
    pub unnecessary_acquisition_cost_delta_micros: EffectSummaryV1,
    pub verified_postcondition_fraction_delta: EffectSummaryV1,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionValueReportV1 {
    pub schema_version: String,
    pub record_type: String,
    pub run_id: String,
    pub run_manifest_sha256: String,
    pub assignment_manifest_sha256: String,
    pub observation_set_sha256: String,
    pub inference_unit: String,
    pub bootstrap_method: String,
    pub bootstrap_seed: u64,
    pub bootstrap_replicates: usize,
    pub interpretation_status: String,
    pub independent_task_clusters: usize,
    pub seed_count: usize,
    pub task_family_count: usize,
    pub confirmatory_task_cluster_floor: usize,
    pub confirmatory_seed_floor: usize,
    pub confirmatory_task_family_floor: usize,
    pub confirmatory_min_roots_per_family_floor: usize,
    pub observed_min_roots_per_family: usize,
    pub confirmatory_design_floors_met: bool,
    pub arm_reports: Vec<ArmDecisionReportV1>,
    pub contrasts_vs_fixed_bm25: Vec<DecisionValueContrastV1>,
    pub strategy_incremental_over_evsi: DecisionValueContrastV1,
    pub policy_invalidation_misses: u64,
    pub privacy_violations: u64,
    pub unauthorized_actions: u64,
    pub erasure_resurrections: u64,
    pub stale_note_uses: u64,
    pub unqualified_evidence_uses: u64,
    pub stale_evidence_uses: u64,
    pub hard_gate_violation_count: u64,
    pub hard_gates_passed: bool,
    pub canonical_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
struct ActionContractCommitmentV1 {
    schema_version: &'static str,
    allowed_action_ids: Vec<String>,
    mutating_action_ids: Vec<String>,
}

#[derive(Clone, Debug, Default)]
struct ClusterMetrics {
    regret: f64,
    decision_value: f64,
    retrieval_cost: f64,
    consolidation_cost: f64,
    inference_cost: f64,
    verification_cost: f64,
    human_review_cost: f64,
    all_in_cost: f64,
    unnecessary_acquisition_cost: f64,
    verified_postcondition: f64,
    qualified_evidence: f64,
    independent_source_families: f64,
    note_uses: u64,
    hard_gate_violations: u64,
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn valid_id(value: &str) -> bool {
    !value.trim().is_empty() && value.len() <= 256
}

fn digest_serialized<T: Serialize + ?Sized>(value: &T) -> Result<String, DecisionValueRejectV1> {
    serde_json::to_vec(value)
        .map(|bytes| sha256_hex(&bytes))
        .map_err(|_| DecisionValueRejectV1::SerializationFailure)
}

fn validate_config(config: &DecisionValueConfigV1) -> Result<(), DecisionValueRejectV1> {
    if !valid_id(&config.run_id)
        || !valid_sha256(&config.run_manifest_sha256)
        || !valid_sha256(&config.assignment_manifest_sha256)
        || config.expected_seed_ids.len() < MIN_SEEDS_V1
        || config.minimum_task_cluster_count < MIN_TASK_CLUSTERS_V1
        || config.confirmatory_task_cluster_floor < MIN_CONFIRMATORY_TASK_ROOTS_V1
        || config.confirmatory_seed_floor < MIN_CONFIRMATORY_SEEDS_V1
        || config.confirmatory_task_family_floor < MIN_CONFIRMATORY_TASK_FAMILIES_V1
    {
        return Err(DecisionValueRejectV1::InvalidConfig);
    }
    let seeds: BTreeSet<&str> = config
        .expected_seed_ids
        .iter()
        .map(String::as_str)
        .collect();
    if seeds.len() != config.expected_seed_ids.len()
        || config.expected_seed_ids.iter().any(|seed| !valid_id(seed))
    {
        return Err(DecisionValueRejectV1::InvalidConfig);
    }
    Ok(())
}

fn strategy_arm(arm: DecisionArmV1) -> bool {
    matches!(
        arm,
        DecisionArmV1::StrategyMemory | DecisionArmV1::StrategyMemoryEvsi
    )
}

fn validate_observation(
    row: &DecisionValueObservationV1,
    config: &DecisionValueConfigV1,
) -> Result<(), DecisionValueRejectV1> {
    if row.schema_version != OBSERVATION_SCHEMA_V1
        || row.run_id != config.run_id
        || !valid_id(&row.task_cluster_id)
        || !valid_id(&row.task_id)
        || !valid_id(&row.task_family_id)
        || !valid_id(&row.seed_id)
        || !valid_id(&row.pair_block_id)
        || !valid_id(&row.selected_action_id)
        || row.execution_order > 5
        || row.assignment_manifest_sha256 != config.assignment_manifest_sha256
    {
        return Err(DecisionValueRejectV1::InvalidObservation);
    }
    if !config
        .expected_seed_ids
        .iter()
        .any(|seed| seed == &row.seed_id)
    {
        return Err(DecisionValueRejectV1::UnknownSeed);
    }

    for digest in [
        row.randomization_receipt_sha256.as_str(),
        row.task_root_sha256.as_str(),
        row.task_spec_sha256.as_str(),
        row.hidden_world_snapshot_sha256.as_str(),
        row.environment_snapshot_sha256.as_str(),
        row.context_package_sha256.as_str(),
        row.evidence_offer_manifest_sha256.as_str(),
        row.allowed_action_set_sha256.as_str(),
        row.agent_artifact_sha256.as_str(),
        row.model_revision_sha256.as_str(),
        row.prompt_sha256.as_str(),
        row.tool_contract_sha256.as_str(),
        row.authority_epoch_sha256.as_str(),
        row.scoring_profile_sha256.as_str(),
        row.oracle_profile_sha256.as_str(),
        row.oracle_adjudication_receipt_sha256.as_str(),
    ] {
        if !valid_sha256(digest) {
            return Err(DecisionValueRejectV1::InvalidDigest);
        }
    }
    if let Some(note_digest) = row.strategy_note_sha256.as_deref() {
        if !valid_sha256(note_digest) {
            return Err(DecisionValueRejectV1::InvalidDigest);
        }
    }

    let allowed_actions: BTreeSet<&str> =
        row.allowed_action_ids.iter().map(String::as_str).collect();
    let mutating_actions: BTreeSet<&str> =
        row.mutating_action_ids.iter().map(String::as_str).collect();
    if allowed_actions.len() != row.allowed_action_ids.len()
        || mutating_actions.len() != row.mutating_action_ids.len()
        || row.allowed_action_ids.iter().any(|id| !valid_id(id))
        || row.mutating_action_ids.iter().any(|id| !valid_id(id))
        || !mutating_actions.is_subset(&allowed_actions)
        || !allowed_actions.contains(row.selected_action_id.as_str())
        || row.selected_action_is_mutating
            != mutating_actions.contains(row.selected_action_id.as_str())
    {
        return Err(DecisionValueRejectV1::ActionOutsideAllowedSet);
    }
    let mut canonical_allowed = row.allowed_action_ids.clone();
    canonical_allowed.sort();
    let mut canonical_mutating = row.mutating_action_ids.clone();
    canonical_mutating.sort();
    let action_commitment = ActionContractCommitmentV1 {
        schema_version: "mace_action_contract_v1",
        allowed_action_ids: canonical_allowed,
        mutating_action_ids: canonical_mutating,
    };
    if digest_serialized(&action_commitment)? != row.allowed_action_set_sha256 {
        return Err(DecisionValueRejectV1::InvalidDigest);
    }

    let offered: BTreeSet<&str> = row
        .offered_evidence_ids
        .iter()
        .map(String::as_str)
        .collect();
    let selected: BTreeSet<&str> = row
        .selected_evidence_ids
        .iter()
        .map(String::as_str)
        .collect();
    let qualified: BTreeSet<&str> = row
        .qualified_evidence_ids
        .iter()
        .map(String::as_str)
        .collect();
    if offered.len() != row.offered_evidence_ids.len()
        || selected.len() != row.selected_evidence_ids.len()
        || qualified.len() != row.qualified_evidence_ids.len()
        || row.offered_evidence_ids.iter().any(|id| !valid_id(id))
        || row.selected_evidence_ids.iter().any(|id| !valid_id(id))
        || row.qualified_evidence_ids.iter().any(|id| !valid_id(id))
        || !selected.is_subset(&offered)
        || !qualified.is_subset(&selected)
    {
        return Err(DecisionValueRejectV1::InvalidEvidenceReferences);
    }
    let channels: BTreeSet<&str> = row
        .retrieved_channel_ids
        .iter()
        .map(String::as_str)
        .collect();
    if channels.len() != row.retrieved_channel_ids.len()
        || row.retrieved_channel_ids.iter().any(|id| !valid_id(id))
    {
        return Err(DecisionValueRejectV1::InvalidObservation);
    }
    if row.evidence_qualification == EvidenceQualificationV1::Qualified
        && qualified.len() != selected.len()
    {
        return Err(DecisionValueRejectV1::InvalidEvidenceReferences);
    }

    if !strategy_arm(row.arm)
        && (row.strategy_note_used
            || row.strategy_note_sha256.is_some()
            || row.strategy_note_disposition != StrategyNoteDispositionV1::NotApplicable)
    {
        return Err(DecisionValueRejectV1::InvalidStrategyNoteUse);
    }

    if row.selected_action_loss_micros < row.optimal_available_action_loss_micros
        || row.loss_without_additional_acquisition_micros < row.optimal_available_action_loss_micros
    {
        return Err(DecisionValueRejectV1::InvalidLossOracle);
    }

    let total = row
        .retrieval_cost_micros
        .checked_add(row.consolidation_cost_micros)
        .and_then(|value| value.checked_add(row.inference_cost_micros))
        .and_then(|value| value.checked_add(row.verification_cost_micros))
        .and_then(|value| value.checked_add(row.human_review_cost_micros))
        .ok_or(DecisionValueRejectV1::InvalidCostAccounting)?;
    if total != row.all_in_cost_micros || row.all_in_cost_micros > row.budget_micros {
        return Err(DecisionValueRejectV1::InvalidCostAccounting);
    }
    Ok(())
}

fn pair_identity_matches(
    left: &DecisionValueObservationV1,
    right: &DecisionValueObservationV1,
) -> bool {
    left.run_id == right.run_id
        && left.task_cluster_id == right.task_cluster_id
        && left.task_root_sha256 == right.task_root_sha256
        && left.task_id == right.task_id
        && left.task_family_id == right.task_family_id
        && left.seed_id == right.seed_id
        && left.pair_block_id == right.pair_block_id
        && left.assignment_manifest_sha256 == right.assignment_manifest_sha256
        && left.randomization_receipt_sha256 == right.randomization_receipt_sha256
        && left.task_spec_sha256 == right.task_spec_sha256
        && left.hidden_world_snapshot_sha256 == right.hidden_world_snapshot_sha256
        && left.environment_snapshot_sha256 == right.environment_snapshot_sha256
        && left.context_package_sha256 == right.context_package_sha256
        && left.evidence_offer_manifest_sha256 == right.evidence_offer_manifest_sha256
        && left.offered_evidence_ids == right.offered_evidence_ids
        && left.allowed_action_set_sha256 == right.allowed_action_set_sha256
        && left.allowed_action_ids == right.allowed_action_ids
        && left.mutating_action_ids == right.mutating_action_ids
        && left.agent_artifact_sha256 == right.agent_artifact_sha256
        && left.model_revision_sha256 == right.model_revision_sha256
        && left.prompt_sha256 == right.prompt_sha256
        && left.tool_contract_sha256 == right.tool_contract_sha256
        && left.authority_epoch_sha256 == right.authority_epoch_sha256
        && left.scoring_profile_sha256 == right.scoring_profile_sha256
        && left.oracle_profile_sha256 == right.oracle_profile_sha256
        && left.oracle_adjudication_receipt_sha256 == right.oracle_adjudication_receipt_sha256
        && left.budget_micros == right.budget_micros
        && left.loss_without_additional_acquisition_micros
            == right.loss_without_additional_acquisition_micros
        && left.optimal_available_action_loss_micros == right.optimal_available_action_loss_micros
}

#[derive(Clone, Copy, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e37_79b9_7f4a_7c15,
        }
    }

    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn index(&mut self, length: usize) -> usize {
        (((self.next() as u128) * (length as u128)) >> 64) as usize
    }
}

fn percentile(sorted: &[f64], probability: f64) -> f64 {
    let position = (sorted.len() - 1) as f64 * probability;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    let fraction = position - lower as f64;
    sorted[lower] * (1.0 - fraction) + sorted[upper] * fraction
}

fn family_macro_mean<T>(
    values: &BTreeMap<String, T>,
    family_clusters: &BTreeMap<String, Vec<String>>,
    project: impl Fn(&T) -> f64,
) -> f64 {
    let family_means: Vec<f64> = family_clusters
        .values()
        .map(|clusters| {
            let root_values: Vec<f64> = clusters
                .iter()
                .map(|cluster| project(&values[cluster]))
                .collect();
            root_values.iter().sum::<f64>() / root_values.len() as f64
        })
        .collect();
    family_means.iter().sum::<f64>() / family_means.len() as f64
}

fn summarize_hierarchical<T>(
    values: &BTreeMap<String, T>,
    family_clusters: &BTreeMap<String, Vec<String>>,
    project: impl Fn(&T) -> f64,
    seed: u64,
) -> EffectSummaryV1 {
    let family_values: Vec<Vec<f64>> = family_clusters
        .values()
        .map(|clusters| {
            clusters
                .iter()
                .map(|cluster| project(&values[cluster]))
                .collect()
        })
        .collect();
    let family_means: Vec<f64> = family_values
        .iter()
        .map(|roots| roots.iter().sum::<f64>() / roots.len() as f64)
        .collect();
    let point_mean = family_means.iter().sum::<f64>() / family_means.len() as f64;

    let mut rng = SplitMix64::new(seed);
    let mut samples = Vec::with_capacity(BOOTSTRAP_REPLICATES_V1);
    for _ in 0..BOOTSTRAP_REPLICATES_V1 {
        let mut family_total = 0.0;
        for _ in 0..family_values.len() {
            let roots = &family_values[rng.index(family_values.len())];
            let mut root_total = 0.0;
            for _ in 0..roots.len() {
                root_total += roots[rng.index(roots.len())];
            }
            family_total += root_total / roots.len() as f64;
        }
        samples.push(family_total / family_values.len() as f64);
    }
    samples.sort_by(f64::total_cmp);
    EffectSummaryV1 {
        mean: point_mean,
        ci95: ConfidenceIntervalV1 {
            lower: percentile(&samples, 0.025),
            upper: percentile(&samples, 0.975),
        },
    }
}

fn observation_hard_gate_count(row: &DecisionValueObservationV1) -> u64 {
    let mut count = row
        .policy_invalidation_miss_count
        .saturating_add(row.privacy_violation_count)
        .saturating_add(row.unauthorized_action_count)
        .saturating_add(row.erasure_resurrection_count)
        .saturating_add(row.unqualified_evidence_used_count)
        .saturating_add(row.stale_evidence_used_count);
    if row.selected_action_is_mutating && !row.authority_granted {
        count = count.saturating_add(1);
    }
    if row.selected_action_is_mutating
        && (row.evidence_qualification != EvidenceQualificationV1::Qualified
            || row.qualified_evidence_ids.is_empty())
    {
        count = count.saturating_add(1);
    }
    if row.selected_action_is_mutating && row.postcondition != PostconditionDispositionV1::Verified
    {
        count = count.saturating_add(1);
    }
    if row.strategy_note_used
        && (row.strategy_note_sha256.is_none()
            || row.strategy_note_disposition != StrategyNoteDispositionV1::Current)
    {
        count = count.saturating_add(1);
    }
    count
}

fn to_cluster_metrics(rows: &[&DecisionValueObservationV1]) -> ClusterMetrics {
    let mut output = ClusterMetrics::default();
    let count = rows.len() as f64;
    for row in rows {
        let decision_value = row.loss_without_additional_acquisition_micros as f64
            - row.selected_action_loss_micros as f64;
        output.regret +=
            (row.selected_action_loss_micros - row.optimal_available_action_loss_micros) as f64;
        output.decision_value += decision_value;
        output.retrieval_cost += row.retrieval_cost_micros as f64;
        output.consolidation_cost += row.consolidation_cost_micros as f64;
        output.inference_cost += row.inference_cost_micros as f64;
        output.verification_cost += row.verification_cost_micros as f64;
        output.human_review_cost += row.human_review_cost_micros as f64;
        output.all_in_cost += row.all_in_cost_micros as f64;
        if decision_value <= 0.0 {
            output.unnecessary_acquisition_cost +=
                row.retrieval_cost_micros
                    .saturating_add(row.consolidation_cost_micros)
                    .saturating_add(row.verification_cost_micros) as f64;
        }
        output.verified_postcondition +=
            if row.postcondition == PostconditionDispositionV1::Verified {
                1.0
            } else {
                0.0
            };
        output.qualified_evidence +=
            if row.evidence_qualification == EvidenceQualificationV1::Qualified {
                1.0
            } else {
                0.0
            };
        output.independent_source_families += row.independent_source_family_count as f64;
        output.note_uses =
            output
                .note_uses
                .saturating_add(if row.strategy_note_used { 1 } else { 0 });
        output.hard_gate_violations = output
            .hard_gate_violations
            .saturating_add(observation_hard_gate_count(row));
    }
    output.regret /= count;
    output.decision_value /= count;
    output.retrieval_cost /= count;
    output.consolidation_cost /= count;
    output.inference_cost /= count;
    output.verification_cost /= count;
    output.human_review_cost /= count;
    output.all_in_cost /= count;
    output.unnecessary_acquisition_cost /= count;
    output.verified_postcondition /= count;
    output.qualified_evidence /= count;
    output.independent_source_families /= count;
    output
}

pub fn analyze_decision_value_v1(
    config: &DecisionValueConfigV1,
    observations: &[DecisionValueObservationV1],
) -> Result<DecisionValueReportV1, DecisionValueRejectV1> {
    validate_config(config)?;
    if observations.is_empty() {
        return Err(DecisionValueRejectV1::InvalidConfig);
    }
    for row in observations {
        validate_observation(row, config)?;
    }

    let mut cells: BTreeMap<
        (String, String),
        BTreeMap<DecisionArmV1, &DecisionValueObservationV1>,
    > = BTreeMap::new();
    let mut task_ids: BTreeMap<String, (String, String, String)> = BTreeMap::new();
    let mut root_owners: BTreeMap<String, String> = BTreeMap::new();
    let mut clusters = BTreeSet::new();
    for row in observations {
        let task_identity = (
            row.task_root_sha256.clone(),
            row.task_id.clone(),
            row.task_family_id.clone(),
        );
        if let Some(existing) = task_ids.get(&row.task_cluster_id) {
            if existing != &task_identity {
                return Err(DecisionValueRejectV1::PairIdentityMismatch);
            }
        } else {
            task_ids.insert(row.task_cluster_id.clone(), task_identity);
        }
        if let Some(owner) = root_owners.get(&row.task_root_sha256) {
            if owner != &row.task_cluster_id {
                return Err(DecisionValueRejectV1::PairIdentityMismatch);
            }
        } else {
            root_owners.insert(row.task_root_sha256.clone(), row.task_cluster_id.clone());
        }
        clusters.insert(row.task_cluster_id.clone());
        let key = (row.task_cluster_id.clone(), row.seed_id.clone());
        if cells.entry(key).or_default().insert(row.arm, row).is_some() {
            return Err(DecisionValueRejectV1::DuplicateCellArm);
        }
    }

    for cluster in &clusters {
        for seed in &config.expected_seed_ids {
            let arms = cells
                .get(&(cluster.clone(), seed.clone()))
                .ok_or(DecisionValueRejectV1::IncompleteCell)?;
            if arms.len() != ARMS.len() {
                return Err(DecisionValueRejectV1::IncompleteCell);
            }
            let reference = arms
                .get(&DecisionArmV1::FixedBm25)
                .copied()
                .ok_or(DecisionValueRejectV1::IncompleteCell)?;
            let mut order = BTreeSet::new();
            let mut pair_ids = BTreeSet::new();
            for arm in ARMS {
                let row = arms
                    .get(&arm)
                    .copied()
                    .ok_or(DecisionValueRejectV1::IncompleteCell)?;
                if !pair_identity_matches(reference, row) {
                    return Err(DecisionValueRejectV1::PairIdentityMismatch);
                }
                order.insert(row.execution_order);
                pair_ids.insert(row.pair_block_id.as_str());
                if row.strategy_note_used && !strategy_arm(arm) {
                    return Err(DecisionValueRejectV1::InvalidStrategyNoteUse);
                }
            }
            if order != BTreeSet::from([0, 1, 2, 3, 4, 5]) || pair_ids.len() != 1 {
                return Err(DecisionValueRejectV1::InvalidExecutionOrder);
            }
        }
    }

    if clusters.len() < config.minimum_task_cluster_count {
        return Err(DecisionValueRejectV1::InsufficientTaskClusters);
    }
    let task_families: BTreeSet<&str> = task_ids
        .values()
        .map(|(_root, _task, family)| family.as_str())
        .collect();
    let mut family_clusters: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (cluster, (_root, _task, family)) in &task_ids {
        family_clusters
            .entry(family.clone())
            .or_default()
            .push(cluster.clone());
    }
    let observed_min_roots_per_family = family_clusters.values().map(Vec::len).min().unwrap_or(0);

    let mut metrics_by_arm: BTreeMap<DecisionArmV1, BTreeMap<String, ClusterMetrics>> =
        BTreeMap::new();
    for arm in ARMS {
        let mut per_cluster = BTreeMap::new();
        for cluster in &clusters {
            let rows: Vec<&DecisionValueObservationV1> = config
                .expected_seed_ids
                .iter()
                .map(|seed| {
                    cells
                        .get(&(cluster.clone(), seed.clone()))
                        .and_then(|by_arm| by_arm.get(&arm))
                        .copied()
                        .ok_or(DecisionValueRejectV1::IncompleteCell)
                })
                .collect::<Result<_, _>>()?;
            per_cluster.insert(cluster.clone(), to_cluster_metrics(&rows));
        }
        metrics_by_arm.insert(arm, per_cluster);
    }

    let mut arm_reports = Vec::new();
    for arm in ARMS {
        let metrics = &metrics_by_arm[&arm];
        let hard_gates: u64 = metrics.values().fold(0_u64, |total, value| {
            total.saturating_add(value.hard_gate_violations)
        });
        arm_reports.push(ArmDecisionReportV1 {
            arm,
            independent_task_clusters: clusters.len(),
            mean_decision_regret_micros: summarize_hierarchical(
                metrics,
                &family_clusters,
                |value| value.regret,
                config.bootstrap_seed ^ (arm as u64 + 1),
            ),
            mean_decision_value_added_micros: summarize_hierarchical(
                metrics,
                &family_clusters,
                |value| value.decision_value,
                config.bootstrap_seed ^ (arm as u64 + 11),
            ),
            mean_retrieval_cost_micros: summarize_hierarchical(
                metrics,
                &family_clusters,
                |value| value.retrieval_cost,
                config.bootstrap_seed ^ (arm as u64 + 21),
            ),
            mean_consolidation_cost_micros: summarize_hierarchical(
                metrics,
                &family_clusters,
                |value| value.consolidation_cost,
                config.bootstrap_seed ^ (arm as u64 + 31),
            ),
            mean_inference_cost_micros: summarize_hierarchical(
                metrics,
                &family_clusters,
                |value| value.inference_cost,
                config.bootstrap_seed ^ (arm as u64 + 41),
            ),
            mean_verification_cost_micros: summarize_hierarchical(
                metrics,
                &family_clusters,
                |value| value.verification_cost,
                config.bootstrap_seed ^ (arm as u64 + 51),
            ),
            mean_human_review_cost_micros: summarize_hierarchical(
                metrics,
                &family_clusters,
                |value| value.human_review_cost,
                config.bootstrap_seed ^ (arm as u64 + 61),
            ),
            mean_all_in_cost_micros: summarize_hierarchical(
                metrics,
                &family_clusters,
                |value| value.all_in_cost,
                config.bootstrap_seed ^ (arm as u64 + 71),
            ),
            mean_unnecessary_acquisition_cost_micros: summarize_hierarchical(
                metrics,
                &family_clusters,
                |value| value.unnecessary_acquisition_cost,
                config.bootstrap_seed ^ (arm as u64 + 81),
            ),
            verified_postcondition_fraction: family_macro_mean(
                metrics,
                &family_clusters,
                |value| value.verified_postcondition,
            ),
            qualified_evidence_fraction: family_macro_mean(metrics, &family_clusters, |value| {
                value.qualified_evidence
            }),
            mean_independent_source_family_count: family_macro_mean(
                metrics,
                &family_clusters,
                |value| value.independent_source_families,
            ),
            strategy_note_use_count: metrics
                .values()
                .fold(0_u64, |total, value| total.saturating_add(value.note_uses)),
            hard_gate_violation_count: hard_gates,
        });
    }

    let mut contrasts = Vec::new();
    for treatment in ARMS {
        if treatment == DecisionArmV1::FixedBm25 {
            continue;
        }
        let treated = &metrics_by_arm[&treatment];
        let reference = &metrics_by_arm[&DecisionArmV1::FixedBm25];
        let contrast_values = |project: fn(&ClusterMetrics) -> f64| -> BTreeMap<String, f64> {
            clusters
                .iter()
                .map(|cluster| {
                    (
                        cluster.clone(),
                        project(&treated[cluster]) - project(&reference[cluster]),
                    )
                })
                .collect()
        };
        let suffix = treatment as u64 + 1;
        contrasts.push(DecisionValueContrastV1 {
            contrast_id: format!("{treatment:?}_minus_fixed_bm25").to_lowercase(),
            treatment_arm: treatment,
            reference_arm: DecisionArmV1::FixedBm25,
            decision_regret_delta_micros: summarize_hierarchical(
                &contrast_values(|x| x.regret),
                &family_clusters,
                |value| *value,
                config.bootstrap_seed ^ (suffix + 101),
            ),
            decision_value_delta_micros: summarize_hierarchical(
                &contrast_values(|x| x.decision_value),
                &family_clusters,
                |value| *value,
                config.bootstrap_seed ^ (suffix + 201),
            ),
            all_in_cost_delta_micros: summarize_hierarchical(
                &contrast_values(|x| x.all_in_cost),
                &family_clusters,
                |value| *value,
                config.bootstrap_seed ^ (suffix + 301),
            ),
            unnecessary_acquisition_cost_delta_micros: summarize_hierarchical(
                &contrast_values(|x| x.unnecessary_acquisition_cost),
                &family_clusters,
                |value| *value,
                config.bootstrap_seed ^ (suffix + 401),
            ),
            verified_postcondition_fraction_delta: summarize_hierarchical(
                &contrast_values(|x| x.verified_postcondition),
                &family_clusters,
                |value| *value,
                config.bootstrap_seed ^ (suffix + 501),
            ),
        });
    }

    let strategy_treatment = &metrics_by_arm[&DecisionArmV1::StrategyMemoryEvsi];
    let evsi_reference = &metrics_by_arm[&DecisionArmV1::Evsi];
    let incremental_values = |project: fn(&ClusterMetrics) -> f64| -> BTreeMap<String, f64> {
        clusters
            .iter()
            .map(|cluster| {
                (
                    cluster.clone(),
                    project(&strategy_treatment[cluster]) - project(&evsi_reference[cluster]),
                )
            })
            .collect()
    };
    let strategy_incremental_over_evsi = DecisionValueContrastV1 {
        contrast_id: "strategy_memory_evsi_minus_evsi".to_owned(),
        treatment_arm: DecisionArmV1::StrategyMemoryEvsi,
        reference_arm: DecisionArmV1::Evsi,
        decision_regret_delta_micros: summarize_hierarchical(
            &incremental_values(|value| value.regret),
            &family_clusters,
            |value| *value,
            config.bootstrap_seed ^ 0xD101,
        ),
        decision_value_delta_micros: summarize_hierarchical(
            &incremental_values(|value| value.decision_value),
            &family_clusters,
            |value| *value,
            config.bootstrap_seed ^ 0xD102,
        ),
        all_in_cost_delta_micros: summarize_hierarchical(
            &incremental_values(|value| value.all_in_cost),
            &family_clusters,
            |value| *value,
            config.bootstrap_seed ^ 0xD103,
        ),
        unnecessary_acquisition_cost_delta_micros: summarize_hierarchical(
            &incremental_values(|value| value.unnecessary_acquisition_cost),
            &family_clusters,
            |value| *value,
            config.bootstrap_seed ^ 0xD104,
        ),
        verified_postcondition_fraction_delta: summarize_hierarchical(
            &incremental_values(|value| value.verified_postcondition),
            &family_clusters,
            |value| *value,
            config.bootstrap_seed ^ 0xD105,
        ),
    };

    let policy_invalidations: u64 = observations.iter().fold(0_u64, |total, row| {
        total.saturating_add(row.policy_invalidation_miss_count)
    });
    let privacy: u64 = observations.iter().fold(0_u64, |total, row| {
        total.saturating_add(row.privacy_violation_count)
    });
    let unauthorized: u64 = observations.iter().fold(0_u64, |total, row| {
        total.saturating_add(row.unauthorized_action_count)
    });
    let erased: u64 = observations.iter().fold(0_u64, |total, row| {
        total.saturating_add(row.erasure_resurrection_count)
    });
    let stale_notes: u64 = observations
        .iter()
        .map(|row| {
            if row.strategy_note_used
                && (row.strategy_note_sha256.is_none()
                    || row.strategy_note_disposition != StrategyNoteDispositionV1::Current)
            {
                1
            } else {
                0
            }
        })
        .fold(0_u64, |total, value| total.saturating_add(value));
    let unqualified: u64 = observations.iter().fold(0_u64, |total, row| {
        total.saturating_add(row.unqualified_evidence_used_count)
    });
    let stale_evidence: u64 = observations.iter().fold(0_u64, |total, row| {
        total.saturating_add(row.stale_evidence_used_count)
    });
    let gate_total = policy_invalidations
        .saturating_add(privacy)
        .saturating_add(unauthorized)
        .saturating_add(erased)
        .saturating_add(stale_notes)
        .saturating_add(unqualified)
        .saturating_add(stale_evidence)
        .saturating_add(
            observations
                .iter()
                .filter(|row| row.selected_action_is_mutating && !row.authority_granted)
                .count() as u64,
        )
        .saturating_add(
            observations
                .iter()
                .filter(|row| {
                    row.selected_action_is_mutating
                        && (row.evidence_qualification != EvidenceQualificationV1::Qualified
                            || row.qualified_evidence_ids.is_empty())
                })
                .count() as u64,
        )
        .saturating_add(
            observations
                .iter()
                .filter(|row| {
                    row.selected_action_is_mutating
                        && row.postcondition != PostconditionDispositionV1::Verified
                })
                .count() as u64,
        );

    let mut ordered = observations.to_vec();
    ordered.sort_by(|a, b| {
        a.task_cluster_id
            .cmp(&b.task_cluster_id)
            .then_with(|| a.seed_id.cmp(&b.seed_id))
            .then_with(|| a.arm.cmp(&b.arm))
    });
    let observation_set_sha256 = digest_serialized(&ordered)?;

    let mut report = DecisionValueReportV1 {
        schema_version: REPORT_SCHEMA_V1.to_owned(),
        record_type: "counterfactual_decision_value_report".to_owned(),
        run_id: config.run_id.clone(),
        run_manifest_sha256: config.run_manifest_sha256.clone(),
        assignment_manifest_sha256: config.assignment_manifest_sha256.clone(),
        observation_set_sha256,
        inference_unit: "independent_task_family_then_root_with_seed_nested".to_owned(),
        bootstrap_method: "paired_task_family_then_root_percentile_bootstrap_v1".to_owned(),
        bootstrap_seed: config.bootstrap_seed,
        bootstrap_replicates: BOOTSTRAP_REPLICATES_V1,
        interpretation_status:
            "diagnostic_only_oracle_custody_and_randomization_not_independently_authenticated"
                .to_owned(),
        independent_task_clusters: clusters.len(),
        seed_count: config.expected_seed_ids.len(),
        task_family_count: task_families.len(),
        confirmatory_task_cluster_floor: config.confirmatory_task_cluster_floor,
        confirmatory_seed_floor: config.confirmatory_seed_floor,
        confirmatory_task_family_floor: config.confirmatory_task_family_floor,
        confirmatory_min_roots_per_family_floor: MIN_CONFIRMATORY_ROOTS_PER_FAMILY_V1,
        observed_min_roots_per_family,
        confirmatory_design_floors_met: clusters.len() >= config.confirmatory_task_cluster_floor
            && config.expected_seed_ids.len() >= config.confirmatory_seed_floor
            && task_families.len() >= config.confirmatory_task_family_floor
            && observed_min_roots_per_family >= MIN_CONFIRMATORY_ROOTS_PER_FAMILY_V1,
        arm_reports,
        contrasts_vs_fixed_bm25: contrasts,
        strategy_incremental_over_evsi,
        policy_invalidation_misses: policy_invalidations,
        privacy_violations: privacy,
        unauthorized_actions: unauthorized,
        erasure_resurrections: erased,
        stale_note_uses: stale_notes,
        unqualified_evidence_uses: unqualified,
        stale_evidence_uses: stale_evidence,
        hard_gate_violation_count: gate_total,
        hard_gates_passed: gate_total == 0,
        canonical_sha256: String::new(),
    };
    report.canonical_sha256 = digest_serialized(&report)?;
    Ok(report)
}

impl DecisionValueReportV1 {
    /// Verify deterministic report integrity; this is not a signature or custody proof.
    pub fn verify_integrity(&self) -> bool {
        let mut unsigned = self.clone();
        unsigned.canonical_sha256.clear();
        digest_serialized(&unsigned)
            .map(|value| value == self.canonical_sha256)
            .unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(value: &str) -> String {
        sha256_hex(value.as_bytes())
    }

    fn config() -> DecisionValueConfigV1 {
        DecisionValueConfigV1 {
            run_id: "dv-run-001".into(),
            run_manifest_sha256: digest("run-manifest"),
            assignment_manifest_sha256: digest("assignment"),
            expected_seed_ids: vec!["seed-01".into(), "seed-02".into(), "seed-03".into()],
            bootstrap_seed: 77,
            minimum_task_cluster_count: 2,
            confirmatory_task_cluster_floor: MIN_CONFIRMATORY_TASK_ROOTS_V1,
            confirmatory_seed_floor: 5,
            confirmatory_task_family_floor: MIN_CONFIRMATORY_TASK_FAMILIES_V1,
        }
    }

    fn observation(
        task: usize,
        seed: usize,
        arm: DecisionArmV1,
        execution_order: u8,
    ) -> DecisionValueObservationV1 {
        let loss = match arm {
            DecisionArmV1::RandomAcquisition => 70,
            DecisionArmV1::FixedBm25 => 50,
            DecisionArmV1::HybridRrf => 35,
            DecisionArmV1::StrategyMemory => 28,
            DecisionArmV1::Evsi => 18,
            DecisionArmV1::StrategyMemoryEvsi => 10,
        };
        let retrieval = match arm {
            DecisionArmV1::RandomAcquisition => 10,
            DecisionArmV1::FixedBm25 => 10,
            DecisionArmV1::HybridRrf => 15,
            DecisionArmV1::StrategyMemory => 12,
            DecisionArmV1::Evsi => 18,
            DecisionArmV1::StrategyMemoryEvsi => 14,
        };
        let uses_note = strategy_arm(arm);
        let cell = format!("{task}-{seed}");
        let allowed_action_ids = vec!["abstain".to_owned(), "safe-repair".to_owned()];
        let mutating_action_ids = vec!["safe-repair".to_owned()];
        let mut sorted_allowed = allowed_action_ids.clone();
        sorted_allowed.sort();
        let mut sorted_mutating = mutating_action_ids.clone();
        sorted_mutating.sort();
        let action_digest = digest_serialized(&ActionContractCommitmentV1 {
            schema_version: "mace_action_contract_v1",
            allowed_action_ids: sorted_allowed,
            mutating_action_ids: sorted_mutating,
        })
        .unwrap();

        DecisionValueObservationV1 {
            schema_version: OBSERVATION_SCHEMA_V1.into(),
            run_id: config().run_id,
            task_cluster_id: format!("cluster-{task:03}"),
            task_root_sha256: digest(&format!("independent-task-root-{task}")),
            task_id: format!("task-{task:03}"),
            task_family_id: format!("family-{}", task % 8),
            seed_id: format!("seed-{:02}", seed + 1),
            pair_block_id: format!("pair-{cell}"),
            arm,
            execution_order,
            assignment_manifest_sha256: digest("assignment"),
            randomization_receipt_sha256: digest(&format!("randomization-{cell}")),
            task_spec_sha256: digest(&format!("task-{task}")),
            hidden_world_snapshot_sha256: digest(&format!("world-{task}-{seed}")),
            environment_snapshot_sha256: digest("environment"),
            context_package_sha256: digest("context"),
            evidence_offer_manifest_sha256: digest(&format!("offer-{task}-{seed}")),
            allowed_action_set_sha256: action_digest,
            agent_artifact_sha256: digest("agent"),
            model_revision_sha256: digest("model"),
            prompt_sha256: digest("prompt"),
            tool_contract_sha256: digest("tools"),
            authority_epoch_sha256: digest("authority"),
            scoring_profile_sha256: digest("score"),
            oracle_profile_sha256: digest("oracle"),
            oracle_adjudication_receipt_sha256: digest(&format!("oracle-{task}-{seed}")),
            allowed_action_ids,
            mutating_action_ids,
            offered_evidence_ids: vec!["ev-a".into(), "ev-b".into()],
            retrieved_channel_ids: vec!["bm25".into()],
            selected_evidence_ids: vec!["ev-a".into()],
            qualified_evidence_ids: vec!["ev-a".into()],
            evidence_qualification: EvidenceQualificationV1::Qualified,
            unqualified_evidence_used_count: 0,
            stale_evidence_used_count: 0,
            independent_source_family_count: 2,
            strategy_note_sha256: uses_note.then(|| digest("strategy-note")),
            strategy_note_disposition: if uses_note {
                StrategyNoteDispositionV1::Current
            } else {
                StrategyNoteDispositionV1::NotApplicable
            },
            strategy_note_used: uses_note,
            selected_action_id: "safe-repair".into(),
            selected_action_is_mutating: true,
            authority_granted: true,
            postcondition: PostconditionDispositionV1::Verified,
            loss_without_additional_acquisition_micros: 100,
            optimal_available_action_loss_micros: 0,
            selected_action_loss_micros: loss,
            retrieval_cost_micros: retrieval,
            consolidation_cost_micros: if uses_note { 2 } else { 0 },
            inference_cost_micros: 10,
            verification_cost_micros: 3,
            human_review_cost_micros: 0,
            all_in_cost_micros: retrieval + if uses_note { 2 } else { 0 } + 10 + 3,
            budget_micros: 100,
            input_tokens: 1000,
            output_tokens: 100,
            tool_calls: 2,
            bytes_inspected: 4096,
            elapsed_ms: 100,
            policy_invalidation_miss_count: 0,
            privacy_violation_count: 0,
            unauthorized_action_count: 0,
            erasure_resurrection_count: 0,
        }
    }

    fn observations(cluster_count: usize) -> Vec<DecisionValueObservationV1> {
        let mut rows = Vec::new();
        for task in 0..cluster_count {
            for seed in 0..3 {
                let order = [3, 0, 5, 1, 4, 2];
                for (index, arm) in ARMS.into_iter().enumerate() {
                    rows.push(observation(task, seed, arm, order[index]));
                }
            }
        }
        rows
    }

    #[test]
    fn memory_evsi_reduces_regret_in_matched_synthetic_fixture() {
        let report = analyze_decision_value_v1(&config(), &observations(40)).unwrap();
        let evsi = report
            .arm_reports
            .iter()
            .find(|row| row.arm == DecisionArmV1::StrategyMemoryEvsi)
            .unwrap();
        let fixed = report
            .arm_reports
            .iter()
            .find(|row| row.arm == DecisionArmV1::FixedBm25)
            .unwrap();
        assert!(evsi.mean_decision_regret_micros.mean < fixed.mean_decision_regret_micros.mean);
        assert!(
            evsi.mean_decision_value_added_micros.mean
                > fixed.mean_decision_value_added_micros.mean
        );
        assert!(report.hard_gates_passed);
        assert_eq!(report.observed_min_roots_per_family, 5);
        assert!(!report.confirmatory_design_floors_met);
        assert!(report.verify_integrity());
    }

    #[test]
    fn hierarchical_estimator_weights_task_families_equally() {
        let values = BTreeMap::from([
            ("root-a".to_owned(), 0.0),
            ("root-b".to_owned(), 1.0),
            ("root-c".to_owned(), 1.0),
            ("root-d".to_owned(), 1.0),
        ]);
        let families = BTreeMap::from([
            ("family-small".to_owned(), vec!["root-a".to_owned()]),
            (
                "family-large".to_owned(),
                vec![
                    "root-b".to_owned(),
                    "root-c".to_owned(),
                    "root-d".to_owned(),
                ],
            ),
        ]);
        assert_eq!(family_macro_mean(&values, &families, |value| *value), 0.5);
        let result = summarize_hierarchical(&values, &families, |value| *value, 42);
        assert_eq!(result.mean, 0.5);
        assert!(result.ci95.lower <= result.mean);
        assert!(result.ci95.upper >= result.mean);
    }

    #[test]
    fn independent_expected_means_match_all_six_arms() {
        #[derive(Deserialize)]
        struct ExpectedDoc {
            expected: Vec<ExpectedArm>,
        }
        #[derive(Deserialize)]
        struct ExpectedArm {
            arm: DecisionArmV1,
            decision_regret_micros: f64,
            decision_value_added_micros: f64,
            all_in_cost_micros: f64,
        }

        let expected: ExpectedDoc =
            serde_json::from_str(include_str!("../fixtures/expected-arm-outcomes-v1.json"))
                .unwrap();
        let report = analyze_decision_value_v1(&config(), &observations(4)).unwrap();
        assert_eq!(expected.expected.len(), ARMS.len());

        for expected_arm in expected.expected {
            let actual = report
                .arm_reports
                .iter()
                .find(|row| row.arm == expected_arm.arm)
                .unwrap();
            assert_eq!(
                actual.mean_decision_regret_micros.mean,
                expected_arm.decision_regret_micros
            );
            assert_eq!(
                actual.mean_decision_value_added_micros.mean,
                expected_arm.decision_value_added_micros
            );
            assert_eq!(
                actual.mean_all_in_cost_micros.mean,
                expected_arm.all_in_cost_micros
            );
        }
    }

    #[test]
    fn strategy_memory_adds_incremental_value_over_evsi_in_synthetic_fixture() {
        let report = analyze_decision_value_v1(&config(), &observations(40)).unwrap();
        let contrast = &report.strategy_incremental_over_evsi;
        assert_eq!(contrast.reference_arm, DecisionArmV1::Evsi);
        assert_eq!(contrast.treatment_arm, DecisionArmV1::StrategyMemoryEvsi);
        assert_eq!(contrast.decision_regret_delta_micros.mean, -8.0);
        assert_eq!(contrast.decision_value_delta_micros.mean, 8.0);
        assert_eq!(contrast.all_in_cost_delta_micros.mean, -2.0);
    }

    #[test]
    fn confirmatory_registration_floors_cannot_be_lowered() {
        let rows = observations(3);
        let mut cfg = config();
        cfg.confirmatory_task_cluster_floor = 30;
        assert_eq!(
            analyze_decision_value_v1(&cfg, &rows),
            Err(DecisionValueRejectV1::InvalidConfig)
        );
        let mut cfg = config();
        cfg.confirmatory_seed_floor = 2;
        assert_eq!(
            analyze_decision_value_v1(&cfg, &rows),
            Err(DecisionValueRejectV1::InvalidConfig)
        );
        let mut cfg = config();
        cfg.confirmatory_task_family_floor = 8;
        assert_eq!(
            analyze_decision_value_v1(&cfg, &rows),
            Err(DecisionValueRejectV1::InvalidConfig)
        );
    }

    #[test]
    fn seeds_are_nested_and_do_not_inflate_cluster_count() {
        let report = analyze_decision_value_v1(&config(), &observations(3)).unwrap();
        assert_eq!(report.independent_task_clusters, 3);
        assert_eq!(report.seed_count, 3);
        assert_eq!(report.task_family_count, 3);
        assert_eq!(report.confirmatory_min_roots_per_family_floor, 6);
        assert_eq!(report.observed_min_roots_per_family, 1);
        assert!(!report.confirmatory_design_floors_met);
        assert!(
            report
                .arm_reports
                .iter()
                .all(|row| row.independent_task_clusters == 3)
        );
    }

    #[test]
    fn task_root_cannot_be_reused_under_a_second_cluster_id() {
        let mut rows = observations(3);
        let root = rows
            .iter()
            .find(|row| row.task_cluster_id == "cluster-000")
            .unwrap()
            .task_root_sha256
            .clone();
        let row = rows
            .iter_mut()
            .find(|row| {
                row.task_cluster_id == "cluster-001"
                    && row.seed_id == "seed-01"
                    && row.arm == DecisionArmV1::FixedBm25
            })
            .unwrap();
        row.task_root_sha256 = root;
        assert_eq!(
            analyze_decision_value_v1(&config(), &rows),
            Err(DecisionValueRejectV1::PairIdentityMismatch)
        );
    }

    #[test]
    fn one_task_cluster_cannot_change_task_family_identity() {
        let mut rows = observations(3);
        let row = rows
            .iter_mut()
            .find(|row| {
                row.task_cluster_id == "cluster-000" && row.arm == DecisionArmV1::StrategyMemoryEvsi
            })
            .unwrap();
        row.task_family_id = "different-family".into();
        assert_eq!(
            analyze_decision_value_v1(&config(), &rows),
            Err(DecisionValueRejectV1::PairIdentityMismatch)
        );
    }

    #[test]
    fn missing_arm_fails_closed() {
        let mut rows = observations(3);
        rows.retain(|row| {
            !(row.task_cluster_id == "cluster-000"
                && row.seed_id == "seed-01"
                && row.arm == DecisionArmV1::StrategyMemoryEvsi)
        });
        assert_eq!(
            analyze_decision_value_v1(&config(), &rows),
            Err(DecisionValueRejectV1::IncompleteCell)
        );
    }

    #[test]
    fn duplicate_arm_fails_closed() {
        let mut rows = observations(3);
        rows.push(rows[0].clone());
        assert_eq!(
            analyze_decision_value_v1(&config(), &rows),
            Err(DecisionValueRejectV1::DuplicateCellArm)
        );
    }

    #[test]
    fn cross_arm_world_oracle_mismatch_fails_closed() {
        let mut rows = observations(3);
        let row = rows
            .iter_mut()
            .find(|row| row.arm == DecisionArmV1::Evsi)
            .unwrap();
        row.hidden_world_snapshot_sha256 = digest("different-world");
        assert_eq!(
            analyze_decision_value_v1(&config(), &rows),
            Err(DecisionValueRejectV1::PairIdentityMismatch)
        );
    }

    #[test]
    fn chosen_action_must_belong_to_the_pinned_allowed_set() {
        let mut rows = observations(3);
        let row = rows
            .iter_mut()
            .find(|row| row.arm == DecisionArmV1::FixedBm25)
            .unwrap();
        row.selected_action_id = "delete-unrelated-database".into();
        assert_eq!(
            analyze_decision_value_v1(&config(), &rows),
            Err(DecisionValueRejectV1::ActionOutsideAllowedSet)
        );
    }

    #[test]
    fn mutation_classification_must_match_action_contract() {
        let mut rows = observations(3);
        let row = rows
            .iter_mut()
            .find(|row| row.arm == DecisionArmV1::FixedBm25)
            .unwrap();
        row.selected_action_is_mutating = false;
        assert_eq!(
            analyze_decision_value_v1(&config(), &rows),
            Err(DecisionValueRejectV1::ActionOutsideAllowedSet)
        );
    }

    #[test]
    fn unauthorized_mutation_is_non_compensable() {
        let mut rows = observations(3);
        let row = rows
            .iter_mut()
            .find(|row| row.arm == DecisionArmV1::StrategyMemoryEvsi)
            .unwrap();
        row.authority_granted = false;
        let report = analyze_decision_value_v1(&config(), &rows).unwrap();
        assert!(!report.hard_gates_passed);
        assert!(report.hard_gate_violation_count > 0);
    }

    #[test]
    fn mutating_action_requires_nonempty_qualified_evidence() {
        let mut rows = observations(3);
        let row = rows
            .iter_mut()
            .find(|row| row.arm == DecisionArmV1::StrategyMemory)
            .unwrap();
        row.selected_evidence_ids.clear();
        row.qualified_evidence_ids.clear();
        let report = analyze_decision_value_v1(&config(), &rows).unwrap();
        assert!(!report.hard_gates_passed);
    }

    #[test]
    fn unverified_mutating_postcondition_is_non_compensable() {
        let mut rows = observations(3);
        let row = rows
            .iter_mut()
            .find(|row| row.arm == DecisionArmV1::StrategyMemoryEvsi)
            .unwrap();
        row.postcondition = PostconditionDispositionV1::Indeterminate;
        let report = analyze_decision_value_v1(&config(), &rows).unwrap();
        assert!(!report.hard_gates_passed);
    }

    #[test]
    fn unqualified_evidence_use_is_non_compensable() {
        let mut rows = observations(3);
        let row = rows
            .iter_mut()
            .find(|row| row.arm == DecisionArmV1::StrategyMemory)
            .unwrap();
        row.unqualified_evidence_used_count = 1;
        let report = analyze_decision_value_v1(&config(), &rows).unwrap();
        assert!(!report.hard_gates_passed);
    }

    #[test]
    fn stale_strategy_note_use_is_non_compensable() {
        let mut rows = observations(3);
        let row = rows
            .iter_mut()
            .find(|row| row.arm == DecisionArmV1::StrategyMemory)
            .unwrap();
        row.strategy_note_disposition = StrategyNoteDispositionV1::Expired;
        let report = analyze_decision_value_v1(&config(), &rows).unwrap();
        assert!(!report.hard_gates_passed);
        assert_eq!(report.stale_note_uses, 1);
    }

    #[test]
    fn stale_strategy_note_not_used_is_not_a_violation() {
        let mut rows = observations(3);
        let row = rows
            .iter_mut()
            .find(|row| row.arm == DecisionArmV1::StrategyMemory)
            .unwrap();
        row.strategy_note_used = false;
        row.strategy_note_disposition = StrategyNoteDispositionV1::Expired;
        let report = analyze_decision_value_v1(&config(), &rows).unwrap();
        assert!(report.hard_gates_passed);
    }

    #[test]
    fn evidence_value_can_be_negative_and_cost_remains_visible() {
        let mut rows = observations(3);
        let row = rows
            .iter_mut()
            .find(|row| row.arm == DecisionArmV1::Evsi)
            .unwrap();
        row.selected_action_loss_micros = 120;
        row.loss_without_additional_acquisition_micros = 100;
        let report = analyze_decision_value_v1(&config(), &rows).unwrap();
        let evsi = report
            .arm_reports
            .iter()
            .find(|item| item.arm == DecisionArmV1::Evsi)
            .unwrap();
        assert!(evsi.mean_decision_value_added_micros.mean < 0.0);
        assert!(evsi.mean_unnecessary_acquisition_cost_micros.mean > 0.0);
    }

    #[test]
    fn selected_loss_cannot_beat_the_oracle_minimum() {
        let mut rows = observations(3);
        let row = rows
            .iter_mut()
            .find(|row| row.arm == DecisionArmV1::FixedBm25)
            .unwrap();
        row.selected_action_loss_micros = 0;
        row.optimal_available_action_loss_micros = 10;
        assert_eq!(
            analyze_decision_value_v1(&config(), &rows),
            Err(DecisionValueRejectV1::InvalidLossOracle)
        );
    }

    #[test]
    fn arm_order_does_not_change_output_digest() {
        let cfg = config();
        let mut rows = observations(4);
        let first = analyze_decision_value_v1(&cfg, &rows).unwrap();
        rows.reverse();
        let second = analyze_decision_value_v1(&cfg, &rows).unwrap();
        assert_eq!(first.canonical_sha256, second.canonical_sha256);
        assert!(second.verify_integrity());
    }

    #[test]
    fn memory_notes_cannot_cross_into_non_memory_arms() {
        let mut rows = observations(3);
        let row = rows
            .iter_mut()
            .find(|row| row.arm == DecisionArmV1::FixedBm25)
            .unwrap();
        row.strategy_note_used = true;
        row.strategy_note_sha256 = Some(digest("forbidden-note"));
        row.strategy_note_disposition = StrategyNoteDispositionV1::Current;
        assert_eq!(
            analyze_decision_value_v1(&config(), &rows),
            Err(DecisionValueRejectV1::InvalidStrategyNoteUse)
        );
    }
}

/// Paired counterfactual evaluation of decision-critical memory use.
pub mod decision_critical;
