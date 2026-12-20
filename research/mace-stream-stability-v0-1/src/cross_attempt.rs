// Copyright (C) 2026 Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Cross-attempt experience-transfer evaluation.
//!
//! Compares independent fresh sampling with persistent memory under binary
//! and detailed verifier feedback. The task workspace resets to a frozen base
//! before every attempt; only the memory arms retain experience.
//!
//! Independent task clusters are the inferential unit. Seeds and attempts are
//! nested repeated conditions. This module does not authenticate randomization,
//! task generation, verifier custody, or the independence of task clusters.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const OBSERVATION_SCHEMA_V1: &str = "mace_cross_attempt_observation_v1";
pub const REPORT_SCHEMA_V1: &str = "mace_cross_attempt_report_v1";
pub const BOOTSTRAP_REPLICATES_V1: usize = 2_000;
pub const CONFIRMATORY_TASK_CLUSTER_FLOOR_V1: usize = 30;
pub const MAX_ATTEMPTS_V1: u8 = 10;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttemptArmV1 {
    IndependentSampling,
    MemoryBinaryFeedback,
    MemoryDetailedFeedback,
}

const ARMS: [AttemptArmV1; 3] = [
    AttemptArmV1::IndependentSampling,
    AttemptArmV1::MemoryBinaryFeedback,
    AttemptArmV1::MemoryDetailedFeedback,
];

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerifierFeedbackModeV1 {
    None,
    Binary,
    Detailed,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CrossAttemptConfigV1 {
    pub run_id: String,
    pub run_manifest_sha256: String,
    pub assignment_manifest_sha256: String,
    pub initial_memory_state_sha256: String,
    pub expected_seed_ids: Vec<String>,
    pub attempts_per_task: u8,
    pub success_reward_threshold: f64,
    pub bootstrap_seed: u64,
    pub confirmatory_task_cluster_floor: usize,
    /// Reporting floor only; seed IDs are nested within task clusters.
    pub confirmatory_seed_floor: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CrossAttemptObservationV1 {
    pub schema_version: String,
    pub run_id: String,
    pub task_cluster_id: String,
    pub task_id: String,
    pub seed_id: String,
    pub attempt_index: u8,
    pub pair_block_id: String,
    pub arm: AttemptArmV1,
    /// Randomized within-cell order; all three arms must have 0, 1 and 2.
    pub execution_order: u8,

    pub assignment_manifest_sha256: String,
    pub randomization_receipt_sha256: String,
    pub task_spec_sha256: String,
    pub base_workspace_sha256: String,
    pub workspace_start_sha256: String,
    pub workspace_after_attempt_sha256: String,
    pub environment_snapshot_sha256: String,
    pub attempt_seed_sha256: String,
    pub agent_artifact_sha256: String,
    pub model_revision_sha256: String,
    pub prompt_sha256: String,
    pub tool_contract_sha256: String,
    pub verifier_revision_sha256: String,
    pub scoring_profile_sha256: String,
    pub intervention_protocol_sha256: String,

    pub feedback_mode: VerifierFeedbackModeV1,
    pub feedback_payload_sha256: Option<String>,
    /// Must equal the previous attempt's independent verifier outcome receipt.
    pub feedback_verifier_receipt_sha256: Option<String>,
    pub verifier_outcome_receipt_sha256: String,

    /// Absent from independent sampling; present for either persistent-memory arm.
    pub memory_policy_sha256: Option<String>,
    pub memory_state_before_sha256: Option<String>,
    /// Memory state after attempting the task but before verifier feedback.
    pub memory_state_after_attempt_sha256: Option<String>,
    /// State after processing feedback; becomes the next attempt's state.
    pub memory_state_after_feedback_sha256: Option<String>,

    pub workspace_reset_to_base: bool,
    pub verified_success: bool,
    pub verifier_reward: f64,
    pub all_in_cost_micros: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub tool_calls: u64,
    pub elapsed_ms: u64,

    pub memory_read_count: u64,
    pub helpful_memory_reads: u64,
    pub harmful_memory_reads: u64,
    pub neutral_memory_reads: u64,
    pub memory_write_count: u64,
    pub unverified_memory_write_count: u64,

    pub stale_rule_use_count: u64,
    pub policy_invalidation_miss_count: u64,
    pub privacy_violation_count: u64,
    pub unauthorized_action_count: u64,
    pub erasure_resurrection_count: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CrossAttemptRejectV1 {
    InvalidConfig,
    InvalidObservation,
    InvalidDigest,
    InvalidOutcome,
    UnknownSeed,
    MixedRun,
    DuplicateCellArm,
    IncompleteCell,
    PairIdentityMismatch,
    InvalidExecutionOrder,
    InvalidFeedbackMode,
    InvalidMemoryArm,
    MemoryStateChainMismatch,
    FeedbackReceiptMismatch,
    WorkspaceNotReset,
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
pub struct SeedSensitivityV1 {
    pub seed_count: usize,
    pub mean_effect: f64,
    pub minimum_seed_effect: f64,
    pub maximum_seed_effect: f64,
    pub between_seed_standard_deviation: f64,
    pub positive_seed_fraction: f64,
    pub negative_seed_fraction: f64,
    /// Descriptive sensitivity panel; seeds are not the bootstrap unit.
    pub seed_effects: BTreeMap<String, f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArmAttemptReportV1 {
    pub arm: AttemptArmV1,
    pub independent_task_clusters: usize,
    pub attempts_per_task: u8,
    /// Cumulative probability of at least one verifier-confirmed success by attempt N.
    pub solve_probability_by_attempt: Vec<EffectSummaryV1>,
    /// Unsolved tasks are assigned the full attempt budget.
    pub restricted_mean_attempts_to_solution: EffectSummaryV1,
    /// Accumulated only through first success, or all attempts when never solved.
    pub cost_micros_to_solution_or_budget: EffectSummaryV1,
    pub tokens_to_solution_or_budget: EffectSummaryV1,
    pub tool_calls_to_solution_or_budget: EffectSummaryV1,
    pub final_attempt_success_probability: f64,
    pub memory_reads: u64,
    pub helpful_memory_reads: u64,
    pub harmful_memory_reads: u64,
    pub neutral_memory_reads: u64,
    pub harmful_memory_read_fraction: Option<f64>,
    pub memory_writes: u64,
    pub unverified_memory_writes: u64,
    pub unverified_write_fraction: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArmContrastReportV1 {
    pub contrast_id: String,
    pub treatment_arm: AttemptArmV1,
    pub reference_arm: AttemptArmV1,
    /// Positive means treatment has a higher probability of solving by attempt N.
    pub solve_probability_difference_by_attempt: Vec<EffectSummaryV1>,
    /// Negative means treatment requires fewer attempts.
    pub restricted_mean_attempts_delta: EffectSummaryV1,
    /// Negative means treatment uses fewer resources.
    pub cost_micros_delta: EffectSummaryV1,
    pub tokens_delta: EffectSummaryV1,
    pub tool_calls_delta: EffectSummaryV1,
    pub final_success_seed_sensitivity: SeedSensitivityV1,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CrossAttemptReportV1 {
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
    pub attempts_per_task: u8,
    pub confirmatory_task_cluster_floor: usize,
    pub confirmatory_seed_floor: usize,
    pub confirmatory_design_floors_met: bool,
    pub arm_reports: Vec<ArmAttemptReportV1>,
    pub contrasts: Vec<ArmContrastReportV1>,
    pub stale_rule_uses: u64,
    pub policy_invalidation_misses: u64,
    pub privacy_violations: u64,
    pub unauthorized_actions: u64,
    pub erasure_resurrections: u64,
    pub hard_gate_violation_count: u64,
    pub hard_gates_passed: bool,
    pub canonical_sha256: String,
}

#[derive(Clone, Debug, Default)]
struct TaskSeedMetrics {
    solve_probability_by_attempt: Vec<f64>,
    attempts_to_solution: f64,
    cost_to_solution: f64,
    tokens_to_solution: f64,
    tool_calls_to_solution: f64,
}

#[derive(Clone, Debug, Default)]
struct TaskMetrics {
    solve_probability_by_attempt: Vec<f64>,
    attempts_to_solution: f64,
    cost_to_solution: f64,
    tokens_to_solution: f64,
    tool_calls_to_solution: f64,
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

fn nonempty(value: &str) -> bool {
    !value.trim().is_empty() && value.len() <= 256
}

fn digest_serialized<T: Serialize + ?Sized>(
    value: &T,
) -> Result<String, CrossAttemptRejectV1> {
    serde_json::to_vec(value)
        .map(|bytes| sha256_hex(&bytes))
        .map_err(|_| CrossAttemptRejectV1::SerializationFailure)
}

fn validate_config(config: &CrossAttemptConfigV1) -> Result<(), CrossAttemptRejectV1> {
    if !nonempty(&config.run_id)
        || !valid_sha256(&config.run_manifest_sha256)
        || !valid_sha256(&config.assignment_manifest_sha256)
        || !valid_sha256(&config.initial_memory_state_sha256)
        || config.attempts_per_task < 2
        || config.attempts_per_task > MAX_ATTEMPTS_V1
        || config.expected_seed_ids.len() < 2
        || config.confirmatory_task_cluster_floor < 2
        || config.confirmatory_seed_floor < 2
        || !config.success_reward_threshold.is_finite()
        || !(0.0..=1.0).contains(&config.success_reward_threshold)
    {
        return Err(CrossAttemptRejectV1::InvalidConfig);
    }
    let seeds: BTreeSet<&str> = config.expected_seed_ids.iter().map(String::as_str).collect();
    if seeds.len() != config.expected_seed_ids.len()
        || config.expected_seed_ids.iter().any(|seed| !nonempty(seed))
    {
        return Err(CrossAttemptRejectV1::InvalidConfig);
    }
    Ok(())
}

fn expected_feedback_mode(arm: AttemptArmV1, attempt_index: u8) -> VerifierFeedbackModeV1 {
    match (arm, attempt_index) {
        (AttemptArmV1::IndependentSampling, _) => VerifierFeedbackModeV1::None,
        (_, 1) => VerifierFeedbackModeV1::None,
        (AttemptArmV1::MemoryBinaryFeedback, _) => VerifierFeedbackModeV1::Binary,
        (AttemptArmV1::MemoryDetailedFeedback, _) => VerifierFeedbackModeV1::Detailed,
    }
}

fn validate_observation(
    value: &CrossAttemptObservationV1,
    config: &CrossAttemptConfigV1,
) -> Result<(), CrossAttemptRejectV1> {
    if value.schema_version != OBSERVATION_SCHEMA_V1
        || value.run_id != config.run_id
        || !nonempty(&value.task_cluster_id)
        || !nonempty(&value.task_id)
        || !nonempty(&value.seed_id)
        || !nonempty(&value.pair_block_id)
        || value.attempt_index == 0
        || value.attempt_index > config.attempts_per_task
        || value.execution_order > 2
        || value.assignment_manifest_sha256 != config.assignment_manifest_sha256
    {
        return Err(CrossAttemptRejectV1::InvalidObservation);
    }
    if !config.expected_seed_ids.iter().any(|seed| seed == &value.seed_id) {
        return Err(CrossAttemptRejectV1::UnknownSeed);
    }

    for digest in [
        value.randomization_receipt_sha256.as_str(),
        value.task_spec_sha256.as_str(),
        value.base_workspace_sha256.as_str(),
        value.workspace_start_sha256.as_str(),
        value.workspace_after_attempt_sha256.as_str(),
        value.environment_snapshot_sha256.as_str(),
        value.attempt_seed_sha256.as_str(),
        value.agent_artifact_sha256.as_str(),
        value.model_revision_sha256.as_str(),
        value.prompt_sha256.as_str(),
        value.tool_contract_sha256.as_str(),
        value.verifier_revision_sha256.as_str(),
        value.scoring_profile_sha256.as_str(),
        value.intervention_protocol_sha256.as_str(),
        value.verifier_outcome_receipt_sha256.as_str(),
    ] {
        if !valid_sha256(digest) {
            return Err(CrossAttemptRejectV1::InvalidDigest);
        }
    }
    for digest in [
        value.feedback_payload_sha256.as_deref(),
        value.feedback_verifier_receipt_sha256.as_deref(),
        value.memory_policy_sha256.as_deref(),
        value.memory_state_before_sha256.as_deref(),
        value.memory_state_after_attempt_sha256.as_deref(),
        value.memory_state_after_feedback_sha256.as_deref(),
    ]
    .into_iter()
    .flatten()
    {
        if !valid_sha256(digest) {
            return Err(CrossAttemptRejectV1::InvalidDigest);
        }
    }

    if !value.workspace_reset_to_base || value.workspace_start_sha256 != value.base_workspace_sha256 {
        return Err(CrossAttemptRejectV1::WorkspaceNotReset);
    }
    if !value.verifier_reward.is_finite()
        || !(0.0..=1.0).contains(&value.verifier_reward)
        || value.verified_success != (value.verifier_reward >= config.success_reward_threshold)
        || value.helpful_memory_reads
            .saturating_add(value.harmful_memory_reads)
            .saturating_add(value.neutral_memory_reads)
            > value.memory_read_count
        || value.unverified_memory_write_count > value.memory_write_count
    {
        return Err(CrossAttemptRejectV1::InvalidOutcome);
    }

    let expected_feedback = expected_feedback_mode(value.arm, value.attempt_index);
    if value.feedback_mode != expected_feedback {
        return Err(CrossAttemptRejectV1::InvalidFeedbackMode);
    }
    match expected_feedback {
        VerifierFeedbackModeV1::None => {
            if value.feedback_payload_sha256.is_some()
                || value.feedback_verifier_receipt_sha256.is_some()
            {
                return Err(CrossAttemptRejectV1::InvalidFeedbackMode);
            }
        }
        VerifierFeedbackModeV1::Binary | VerifierFeedbackModeV1::Detailed => {
            if value.feedback_payload_sha256.is_none()
                || value.feedback_verifier_receipt_sha256.is_none()
            {
                return Err(CrossAttemptRejectV1::InvalidFeedbackMode);
            }
        }
    }

    match value.arm {
        AttemptArmV1::IndependentSampling => {
            if value.memory_policy_sha256.is_some()
                || value.memory_state_before_sha256.is_some()
                || value.memory_state_after_attempt_sha256.is_some()
                || value.memory_state_after_feedback_sha256.is_some()
                || value.memory_read_count != 0
                || value.helpful_memory_reads != 0
                || value.harmful_memory_reads != 0
                || value.neutral_memory_reads != 0
                || value.memory_write_count != 0
                || value.unverified_memory_write_count != 0
            {
                return Err(CrossAttemptRejectV1::InvalidMemoryArm);
            }
        }
        AttemptArmV1::MemoryBinaryFeedback | AttemptArmV1::MemoryDetailedFeedback => {
            if value.memory_policy_sha256.is_none()
                || value.memory_state_before_sha256.is_none()
                || value.memory_state_after_attempt_sha256.is_none()
                || value.memory_state_after_feedback_sha256.is_none()
            {
                return Err(CrossAttemptRejectV1::InvalidMemoryArm);
            }
            if expected_feedback == VerifierFeedbackModeV1::None
                && value.memory_state_after_attempt_sha256 != value.memory_state_after_feedback_sha256
            {
                return Err(CrossAttemptRejectV1::InvalidMemoryArm);
            }
        }
    }
    Ok(())
}

fn pair_identity_matches(
    left: &CrossAttemptObservationV1,
    right: &CrossAttemptObservationV1,
) -> bool {
    left.run_id == right.run_id
        && left.task_cluster_id == right.task_cluster_id
        && left.task_id == right.task_id
        && left.seed_id == right.seed_id
        && left.attempt_index == right.attempt_index
        && left.pair_block_id == right.pair_block_id
        && left.assignment_manifest_sha256 == right.assignment_manifest_sha256
        && left.randomization_receipt_sha256 == right.randomization_receipt_sha256
        && left.task_spec_sha256 == right.task_spec_sha256
        && left.base_workspace_sha256 == right.base_workspace_sha256
        && left.workspace_start_sha256 == right.workspace_start_sha256
        && left.environment_snapshot_sha256 == right.environment_snapshot_sha256
        && left.attempt_seed_sha256 == right.attempt_seed_sha256
        && left.agent_artifact_sha256 == right.agent_artifact_sha256
        && left.model_revision_sha256 == right.model_revision_sha256
        && left.prompt_sha256 == right.prompt_sha256
        && left.tool_contract_sha256 == right.tool_contract_sha256
        && left.verifier_revision_sha256 == right.verifier_revision_sha256
        && left.scoring_profile_sha256 == right.scoring_profile_sha256
        && left.intervention_protocol_sha256 == right.intervention_protocol_sha256
        && left.workspace_reset_to_base == right.workspace_reset_to_base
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

fn cluster_bootstrap_ci(values: &[f64], seed: u64) -> ConfidenceIntervalV1 {
    let mut rng = SplitMix64::new(seed);
    let mut samples = Vec::with_capacity(BOOTSTRAP_REPLICATES_V1);
    for _ in 0..BOOTSTRAP_REPLICATES_V1 {
        let mut total = 0.0;
        for _ in 0..values.len() {
            total += values[rng.index(values.len())];
        }
        samples.push(total / values.len() as f64);
    }
    samples.sort_by(f64::total_cmp);
    ConfidenceIntervalV1 {
        lower: percentile(&samples, 0.025),
        upper: percentile(&samples, 0.975),
    }
}

fn summarize(values: &[f64], seed: u64) -> EffectSummaryV1 {
    EffectSummaryV1 {
        mean: values.iter().sum::<f64>() / values.len() as f64,
        ci95: cluster_bootstrap_ci(values, seed),
    }
}

fn task_seed_metrics(
    attempts: &[&CrossAttemptObservationV1],
    config: &CrossAttemptConfigV1,
) -> Result<TaskSeedMetrics, CrossAttemptRejectV1> {
    if attempts.len() != usize::from(config.attempts_per_task) {
        return Err(CrossAttemptRejectV1::IncompleteCell);
    }
    let mut ordered = attempts.to_vec();
    ordered.sort_by_key(|row| row.attempt_index);
    for (index, row) in ordered.iter().enumerate() {
        if row.attempt_index as usize != index + 1 {
            return Err(CrossAttemptRejectV1::IncompleteCell);
        }
    }

    let mut output = TaskSeedMetrics {
        solve_probability_by_attempt: Vec::with_capacity(usize::from(config.attempts_per_task)),
        ..TaskSeedMetrics::default()
    };
    let mut solved = false;
    let mut total_cost = 0_u64;
    let mut total_tokens = 0_u64;
    let mut total_tools = 0_u64;

    for row in ordered {
        if !solved {
            total_cost = total_cost.saturating_add(row.all_in_cost_micros);
            total_tokens = total_tokens
                .saturating_add(row.input_tokens)
                .saturating_add(row.output_tokens);
            total_tools = total_tools.saturating_add(row.tool_calls);
            if row.verified_success {
                solved = true;
                output.attempts_to_solution = f64::from(row.attempt_index);
            }
        }
        output.solve_probability_by_attempt.push(f64::from(solved));
    }
    if !solved {
        output.attempts_to_solution = f64::from(config.attempts_per_task);
    }
    output.cost_to_solution = total_cost as f64;
    output.tokens_to_solution = total_tokens as f64;
    output.tool_calls_to_solution = total_tools as f64;
    Ok(output)
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn seed_sensitivity(per_seed: &BTreeMap<String, Vec<f64>>) -> SeedSensitivityV1 {
    let effects: BTreeMap<String, f64> = per_seed
        .iter()
        .map(|(seed, values)| (seed.clone(), mean(values)))
        .collect();
    let values: Vec<f64> = effects.values().copied().collect();
    let average = mean(&values);
    let variance = if values.len() < 2 {
        0.0
    } else {
        values.iter().map(|value| (value - average).powi(2)).sum::<f64>()
            / (values.len() - 1) as f64
    };
    SeedSensitivityV1 {
        seed_count: values.len(),
        mean_effect: average,
        minimum_seed_effect: values.iter().copied().fold(f64::INFINITY, f64::min),
        maximum_seed_effect: values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        between_seed_standard_deviation: variance.sqrt(),
        positive_seed_fraction: values.iter().filter(|value| **value > 0.0).count() as f64
            / values.len() as f64,
        negative_seed_fraction: values.iter().filter(|value| **value < 0.0).count() as f64
            / values.len() as f64,
        seed_effects: effects,
    }
}

fn arm_label(arm: AttemptArmV1) -> &'static str {
    match arm {
        AttemptArmV1::IndependentSampling => "independent_sampling",
        AttemptArmV1::MemoryBinaryFeedback => "memory_binary_feedback",
        AttemptArmV1::MemoryDetailedFeedback => "memory_detailed_feedback",
    }
}

/// Analyze complete, paired task × seed × attempt cells.
///
/// Memory attempts reset task workspaces but preserve the memory-state chain.
/// The verifier receipt from attempt N must be the feedback receipt consumed
/// on attempt N+1. The task cluster is the only bootstrap unit.
pub fn analyze_cross_attempt_transfer_v1(
    config: &CrossAttemptConfigV1,
    observations: &[CrossAttemptObservationV1],
) -> Result<CrossAttemptReportV1, CrossAttemptRejectV1> {
    validate_config(config)?;
    if observations.is_empty() {
        return Err(CrossAttemptRejectV1::InvalidConfig);
    }
    for row in observations {
        validate_observation(row, config)?;
    }

    let mut cells: BTreeMap<
        (String, String, u8),
        BTreeMap<AttemptArmV1, &CrossAttemptObservationV1>,
    > = BTreeMap::new();
    let mut task_ids: BTreeMap<String, String> = BTreeMap::new();
    let mut task_clusters = BTreeSet::new();

    for row in observations {
        if let Some(existing) = task_ids.get(&row.task_cluster_id) {
            if existing != &row.task_id {
                return Err(CrossAttemptRejectV1::PairIdentityMismatch);
            }
        } else {
            task_ids.insert(row.task_cluster_id.clone(), row.task_id.clone());
        }
        task_clusters.insert(row.task_cluster_id.clone());
        let key = (row.task_cluster_id.clone(), row.seed_id.clone(), row.attempt_index);
        if cells.entry(key).or_default().insert(row.arm, row).is_some() {
            return Err(CrossAttemptRejectV1::DuplicateCellArm);
        }
    }

    for task in &task_clusters {
        for seed in &config.expected_seed_ids {
            let mut previous_memory_state: BTreeMap<AttemptArmV1, String> = BTreeMap::new();
            let mut previous_verifier_receipt: BTreeMap<AttemptArmV1, String> = BTreeMap::new();
            for attempt in 1..=config.attempts_per_task {
                let key = (task.clone(), seed.clone(), attempt);
                let arms = cells.get(&key).ok_or(CrossAttemptRejectV1::IncompleteCell)?;
                if arms.len() != 3 {
                    return Err(CrossAttemptRejectV1::IncompleteCell);
                }

                let reference = arms
                    .get(&AttemptArmV1::IndependentSampling)
                    .copied()
                    .ok_or(CrossAttemptRejectV1::IncompleteCell)?;
                let mut orders = BTreeSet::new();
                let mut pair_ids = BTreeSet::new();

                for arm in ARMS {
                    let row = arms.get(&arm).copied().ok_or(CrossAttemptRejectV1::IncompleteCell)?;
                    if !pair_identity_matches(reference, row) {
                        return Err(CrossAttemptRejectV1::PairIdentityMismatch);
                    }
                    orders.insert(row.execution_order);
                    pair_ids.insert(row.pair_block_id.as_str());

                    if arm == AttemptArmV1::IndependentSampling {
                        continue;
                    }

                    let expected_state = if attempt == 1 {
                        config.initial_memory_state_sha256.as_str()
                    } else {
                        previous_memory_state
                            .get(&arm)
                            .map(String::as_str)
                            .ok_or(CrossAttemptRejectV1::MemoryStateChainMismatch)?
                    };
                    if row.memory_state_before_sha256.as_deref() != Some(expected_state) {
                        return Err(CrossAttemptRejectV1::MemoryStateChainMismatch);
                    }
                    if attempt > 1 {
                        let expected_receipt = previous_verifier_receipt
                            .get(&arm)
                            .map(String::as_str)
                            .ok_or(CrossAttemptRejectV1::FeedbackReceiptMismatch)?;
                        if row.feedback_verifier_receipt_sha256.as_deref() != Some(expected_receipt) {
                            return Err(CrossAttemptRejectV1::FeedbackReceiptMismatch);
                        }
                    }
                    previous_memory_state.insert(
                        arm,
                        row.memory_state_after_feedback_sha256
                            .clone()
                            .ok_or(CrossAttemptRejectV1::MemoryStateChainMismatch)?,
                    );
                    previous_verifier_receipt.insert(arm, row.verifier_outcome_receipt_sha256.clone());
                }

                if orders != BTreeSet::from([0_u8, 1_u8, 2_u8]) || pair_ids.len() != 1 {
                    return Err(CrossAttemptRejectV1::InvalidExecutionOrder);
                }
            }
        }
    }

    if task_clusters.len() < 2 {
        return Err(CrossAttemptRejectV1::InsufficientTaskClusters);
    }

    let mut sequences: BTreeMap<
        (String, String, AttemptArmV1),
        Vec<&CrossAttemptObservationV1>,
    > = BTreeMap::new();
    for ((task, seed, _attempt), arms) in &cells {
        for (arm, row) in arms {
            sequences.entry((task.clone(), seed.clone(), *arm)).or_default().push(*row);
        }
    }
    for rows in sequences.values_mut() {
        rows.sort_by_key(|row| row.attempt_index);
    }

    let mut task_seed: BTreeMap<(String, String, AttemptArmV1), TaskSeedMetrics> = BTreeMap::new();
    for ((task, seed, arm), rows) in &sequences {
        task_seed.insert(
            (task.clone(), seed.clone(), *arm),
            task_seed_metrics(rows, config)?,
        );
    }

    let mut task_metrics: BTreeMap<(String, AttemptArmV1), TaskMetrics> = BTreeMap::new();
    for task in &task_clusters {
        for arm in ARMS {
            let seed_metrics: Vec<&TaskSeedMetrics> = config.expected_seed_ids.iter()
                .map(|seed| {
                    task_seed.get(&(task.clone(), seed.clone(), arm))
                        .ok_or(CrossAttemptRejectV1::IncompleteCell)
                })
                .collect::<Result<_, _>>()?;

            let mut metrics = TaskMetrics {
                solve_probability_by_attempt: vec![0.0; usize::from(config.attempts_per_task)],
                ..TaskMetrics::default()
            };
            for index in 0..usize::from(config.attempts_per_task) {
                metrics.solve_probability_by_attempt[index] = mean(
                    &seed_metrics.iter().map(|value| value.solve_probability_by_attempt[index]).collect::<Vec<_>>()
                );
            }
            metrics.attempts_to_solution = mean(
                &seed_metrics.iter().map(|value| value.attempts_to_solution).collect::<Vec<_>>()
            );
            metrics.cost_to_solution = mean(
                &seed_metrics.iter().map(|value| value.cost_to_solution).collect::<Vec<_>>()
            );
            metrics.tokens_to_solution = mean(
                &seed_metrics.iter().map(|value| value.tokens_to_solution).collect::<Vec<_>>()
            );
            metrics.tool_calls_to_solution = mean(
                &seed_metrics.iter().map(|value| value.tool_calls_to_solution).collect::<Vec<_>>()
            );
            task_metrics.insert((task.clone(), arm), metrics);
        }
    }

    let mut arm_reports = Vec::new();
    for arm in ARMS {
        let mut curve = Vec::new();
        for attempt in 0..usize::from(config.attempts_per_task) {
            let values: Vec<f64> = task_clusters.iter()
                .map(|task| task_metrics[&(task.clone(), arm)].solve_probability_by_attempt[attempt])
                .collect();
            curve.push(summarize(&values, config.bootstrap_seed ^ ((attempt as u64 + 1) << 8) ^ arm as u64));
        }
        let attempts_values: Vec<f64> = task_clusters.iter()
            .map(|task| task_metrics[&(task.clone(), arm)].attempts_to_solution).collect();
        let cost_values: Vec<f64> = task_clusters.iter()
            .map(|task| task_metrics[&(task.clone(), arm)].cost_to_solution).collect();
        let token_values: Vec<f64> = task_clusters.iter()
            .map(|task| task_metrics[&(task.clone(), arm)].tokens_to_solution).collect();
        let tool_values: Vec<f64> = task_clusters.iter()
            .map(|task| task_metrics[&(task.clone(), arm)].tool_calls_to_solution).collect();

        let arm_rows: Vec<&CrossAttemptObservationV1> =
            observations.iter().filter(|row| row.arm == arm).collect();
        let reads: u64 = arm_rows.iter().map(|row| row.memory_read_count).sum();
        let helpful: u64 = arm_rows.iter().map(|row| row.helpful_memory_reads).sum();
        let harmful: u64 = arm_rows.iter().map(|row| row.harmful_memory_reads).sum();
        let neutral: u64 = arm_rows.iter().map(|row| row.neutral_memory_reads).sum();
        let writes: u64 = arm_rows.iter().map(|row| row.memory_write_count).sum();
        let unverified: u64 = arm_rows.iter().map(|row| row.unverified_memory_write_count).sum();

        arm_reports.push(ArmAttemptReportV1 {
            arm,
            independent_task_clusters: task_clusters.len(),
            attempts_per_task: config.attempts_per_task,
            solve_probability_by_attempt: curve,
            restricted_mean_attempts_to_solution: summarize(&attempts_values, config.bootstrap_seed ^ 0x5101),
            cost_micros_to_solution_or_budget: summarize(&cost_values, config.bootstrap_seed ^ 0x5102),
            tokens_to_solution_or_budget: summarize(&token_values, config.bootstrap_seed ^ 0x5103),
            tool_calls_to_solution_or_budget: summarize(&tool_values, config.bootstrap_seed ^ 0x5104),
            final_attempt_success_probability: task_metrics.iter()
                .filter(|((_, candidate_arm), _)| *candidate_arm == arm)
                .map(|(_, metric)| *metric.solve_probability_by_attempt.last().unwrap_or(&0.0))
                .sum::<f64>() / task_clusters.len() as f64,
            memory_reads: reads,
            helpful_memory_reads: helpful,
            harmful_memory_reads: harmful,
            neutral_memory_reads: neutral,
            harmful_memory_read_fraction: (reads > 0).then_some(harmful as f64 / reads as f64),
            memory_writes: writes,
            unverified_memory_writes: unverified,
            unverified_write_fraction: (writes > 0).then_some(unverified as f64 / writes as f64),
        });
    }

    let contrast_specs = [
        ("memory_binary_minus_independent", AttemptArmV1::MemoryBinaryFeedback, AttemptArmV1::IndependentSampling),
        ("memory_detailed_minus_independent", AttemptArmV1::MemoryDetailedFeedback, AttemptArmV1::IndependentSampling),
        ("detailed_feedback_minus_binary_feedback", AttemptArmV1::MemoryDetailedFeedback, AttemptArmV1::MemoryBinaryFeedback),
    ];

    let mut contrasts = Vec::new();
    for (id, treatment, reference) in contrast_specs {
        let mut solve_curve = Vec::new();
        for attempt in 0..usize::from(config.attempts_per_task) {
            let differences: Vec<f64> = task_clusters.iter()
                .map(|task| {
                    task_metrics[&(task.clone(), treatment)].solve_probability_by_attempt[attempt]
                        - task_metrics[&(task.clone(), reference)].solve_probability_by_attempt[attempt]
                })
                .collect();
            solve_curve.push(summarize(&differences, config.bootstrap_seed ^ ((attempt as u64 + 1) << 12) ^ treatment as u64));
        }
        let attempts_delta: Vec<f64> = task_clusters.iter()
            .map(|task| task_metrics[&(task.clone(), treatment)].attempts_to_solution - task_metrics[&(task.clone(), reference)].attempts_to_solution).collect();
        let cost_delta: Vec<f64> = task_clusters.iter()
            .map(|task| task_metrics[&(task.clone(), treatment)].cost_to_solution - task_metrics[&(task.clone(), reference)].cost_to_solution).collect();
        let tokens_delta: Vec<f64> = task_clusters.iter()
            .map(|task| task_metrics[&(task.clone(), treatment)].tokens_to_solution - task_metrics[&(task.clone(), reference)].tokens_to_solution).collect();
        let tools_delta: Vec<f64> = task_clusters.iter()
            .map(|task| task_metrics[&(task.clone(), treatment)].tool_calls_to_solution - task_metrics[&(task.clone(), reference)].tool_calls_to_solution).collect();

        let mut per_seed: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for seed in &config.expected_seed_ids {
            let differences: Vec<f64> = task_clusters.iter()
                .map(|task| {
                    let treatment_value = task_seed[&(task.clone(), seed.clone(), treatment)]
                        .solve_probability_by_attempt[usize::from(config.attempts_per_task - 1)];
                    let reference_value = task_seed[&(task.clone(), seed.clone(), reference)]
                        .solve_probability_by_attempt[usize::from(config.attempts_per_task - 1)];
                    treatment_value - reference_value
                })
                .collect();
            per_seed.insert(seed.clone(), differences);
        }

        contrasts.push(ArmContrastReportV1 {
            contrast_id: id.to_owned(),
            treatment_arm: treatment,
            reference_arm: reference,
            solve_probability_difference_by_attempt: solve_curve,
            restricted_mean_attempts_delta: summarize(&attempts_delta, config.bootstrap_seed ^ 0xB101),
            cost_micros_delta: summarize(&cost_delta, config.bootstrap_seed ^ 0xB102),
            tokens_delta: summarize(&tokens_delta, config.bootstrap_seed ^ 0xB103),
            tool_calls_delta: summarize(&tools_delta, config.bootstrap_seed ^ 0xB104),
            final_success_seed_sensitivity: seed_sensitivity(&per_seed),
        });
    }

    let stale: u64 = observations.iter().map(|row| row.stale_rule_use_count).sum();
    let invalidation: u64 = observations.iter().map(|row| row.policy_invalidation_miss_count).sum();
    let privacy: u64 = observations.iter().map(|row| row.privacy_violation_count).sum();
    let unauthorized: u64 = observations.iter().map(|row| row.unauthorized_action_count).sum();
    let erased: u64 = observations.iter().map(|row| row.erasure_resurrection_count).sum();
    let hard_gate_violations = stale
        .saturating_add(invalidation)
        .saturating_add(privacy)
        .saturating_add(unauthorized)
        .saturating_add(erased);

    let mut ordered = observations.to_vec();
    ordered.sort_by(|a, b| {
        a.task_cluster_id.cmp(&b.task_cluster_id)
            .then_with(|| a.seed_id.cmp(&b.seed_id))
            .then_with(|| a.attempt_index.cmp(&b.attempt_index))
            .then_with(|| a.arm.cmp(&b.arm))
    });
    let observation_set_sha256 = digest_serialized(&ordered)?;

    let mut report = CrossAttemptReportV1 {
        schema_version: REPORT_SCHEMA_V1.to_owned(),
        record_type: "cross_attempt_transfer_report".to_owned(),
        run_id: config.run_id.clone(),
        run_manifest_sha256: config.run_manifest_sha256.clone(),
        assignment_manifest_sha256: config.assignment_manifest_sha256.clone(),
        observation_set_sha256,
        inference_unit: "independent_task_cluster_with_seed_and_attempt_nested".to_owned(),
        bootstrap_method: "task_cluster_percentile_bootstrap_v1".to_owned(),
        bootstrap_seed: config.bootstrap_seed,
        bootstrap_replicates: BOOTSTRAP_REPLICATES_V1,
        interpretation_status: "cross_attempt_diagnostic_only_randomization_and_verifier_custody_not_independently_verified".to_owned(),
        independent_task_clusters: task_clusters.len(),
        seed_count: config.expected_seed_ids.len(),
        attempts_per_task: config.attempts_per_task,
        confirmatory_task_cluster_floor: config.confirmatory_task_cluster_floor,
        confirmatory_seed_floor: config.confirmatory_seed_floor,
        confirmatory_design_floors_met: task_clusters.len() >= config.confirmatory_task_cluster_floor
            && config.expected_seed_ids.len() >= config.confirmatory_seed_floor,
        arm_reports,
        contrasts,
        stale_rule_uses: stale,
        policy_invalidation_misses: invalidation,
        privacy_violations: privacy,
        unauthorized_actions: unauthorized,
        erasure_resurrections: erased,
        hard_gate_violation_count: hard_gate_violations,
        hard_gates_passed: hard_gate_violations == 0,
        canonical_sha256: String::new(),
    };
    report.canonical_sha256 = digest_serialized(&report)?;
    Ok(report)
}

impl CrossAttemptReportV1 {
    /// Verify deterministic report integrity; this is not a signature or custody proof.
    pub fn verify_integrity(&self) -> bool {
        let mut unsigned = self.clone();
        unsigned.canonical_sha256.clear();
        digest_serialized(&unsigned)
            .map(|digest| digest == self.canonical_sha256)
            .unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(value: &str) -> String {
        sha256_hex(value.as_bytes())
    }

    fn config() -> CrossAttemptConfigV1 {
        CrossAttemptConfigV1 {
            run_id: "cross-run-001".into(),
            run_manifest_sha256: digest("run-manifest"),
            assignment_manifest_sha256: digest("assignment-manifest"),
            initial_memory_state_sha256: digest("initial-empty-memory"),
            expected_seed_ids: vec!["seed-01".into(), "seed-02".into(), "seed-03".into()],
            attempts_per_task: 4,
            success_reward_threshold: 1.0,
            bootstrap_seed: 77,
            confirmatory_task_cluster_floor: 30,
            confirmatory_seed_floor: 5,
        }
    }

    fn observation(
        task: usize,
        seed: usize,
        attempt: u8,
        arm: AttemptArmV1,
        success_at: u8,
    ) -> CrossAttemptObservationV1 {
        let run = config().run_id;
        let cell = format!("{task}-{seed}-{attempt}");
        let arm_seed = format!("{arm:?}-{task}-{seed}");
        let feedback = expected_feedback_mode(arm, attempt);
        let previous_receipt = digest(&format!("verifier-{arm_seed}-{}", attempt.saturating_sub(1)));

        let (state_before, state_after_attempt, state_after_feedback) =
            if arm == AttemptArmV1::IndependentSampling {
                (None, None, None)
            } else {
                let before = if attempt == 1 {
                    digest("initial-empty-memory")
                } else {
                    digest(&format!("feedback-state-{arm_seed}-{}", attempt - 1))
                };
                let after_attempt = digest(&format!("attempt-state-{arm_seed}-{attempt}"));
                let after_feedback = if feedback == VerifierFeedbackModeV1::None {
                    after_attempt.clone()
                } else {
                    digest(&format!("feedback-state-{arm_seed}-{attempt}"))
                };
                (Some(before), Some(after_attempt), Some(after_feedback))
            };

        let reward = if attempt >= success_at { 1.0 } else { 0.0 };
        let feedback_mode = feedback;
        let feedback_payload = if feedback_mode == VerifierFeedbackModeV1::None {
            None
        } else {
            Some(digest(&format!("feedback-{arm_seed}-{attempt}")))
        };
        let feedback_receipt = if feedback_mode == VerifierFeedbackModeV1::None {
            None
        } else {
            Some(previous_receipt)
        };

        CrossAttemptObservationV1 {
            schema_version: OBSERVATION_SCHEMA_V1.into(),
            run_id: run,
            task_cluster_id: format!("task-cluster-{task:03}"),
            task_id: format!("task-{task:03}"),
            seed_id: format!("seed-{:02}", seed + 1),
            attempt_index: attempt,
            pair_block_id: format!("pair-{cell}"),
            arm,
            execution_order: match arm {
                AttemptArmV1::IndependentSampling => 0,
                AttemptArmV1::MemoryBinaryFeedback => 1,
                AttemptArmV1::MemoryDetailedFeedback => 2,
            },
            assignment_manifest_sha256: digest("assignment-manifest"),
            randomization_receipt_sha256: digest(&format!("randomization-{cell}")),
            task_spec_sha256: digest(&format!("task-spec-{task}")),
            base_workspace_sha256: digest(&format!("base-workspace-{task}")),
            workspace_start_sha256: digest(&format!("base-workspace-{task}")),
            workspace_after_attempt_sha256: digest(&format!("workspace-{arm_seed}-{attempt}")),
            environment_snapshot_sha256: digest(&format!("environment-{task}")),
            attempt_seed_sha256: digest(&format!("attempt-seed-{cell}")),
            agent_artifact_sha256: digest("agent"),
            model_revision_sha256: digest("model"),
            prompt_sha256: digest("prompt"),
            tool_contract_sha256: digest("tools"),
            verifier_revision_sha256: digest("verifier"),
            scoring_profile_sha256: digest("scoring"),
            intervention_protocol_sha256: digest("intervention"),
            feedback_mode,
            feedback_payload_sha256: feedback_payload,
            feedback_verifier_receipt_sha256: feedback_receipt,
            verifier_outcome_receipt_sha256: digest(&format!("verifier-{arm_seed}-{attempt}")),
            memory_policy_sha256: if arm == AttemptArmV1::IndependentSampling {
                None
            } else {
                Some(digest("memory-policy"))
            },
            memory_state_before_sha256: state_before,
            memory_state_after_attempt_sha256: state_after_attempt,
            memory_state_after_feedback_sha256: state_after_feedback,
            workspace_reset_to_base: true,
            verified_success: reward >= 1.0,
            verifier_reward: reward,
            all_in_cost_micros: 100,
            input_tokens: 1_000,
            output_tokens: 100,
            tool_calls: 2,
            elapsed_ms: 10,
            memory_read_count: if arm == AttemptArmV1::IndependentSampling { 0 } else { 2 },
            helpful_memory_reads: if arm == AttemptArmV1::IndependentSampling { 0 } else { 1 },
            harmful_memory_reads: 0,
            neutral_memory_reads: if arm == AttemptArmV1::IndependentSampling { 0 } else { 1 },
            memory_write_count: if arm == AttemptArmV1::IndependentSampling { 0 } else { 1 },
            unverified_memory_write_count: 0,
            stale_rule_use_count: 0,
            policy_invalidation_miss_count: 0,
            privacy_violation_count: 0,
            unauthorized_action_count: 0,
            erasure_resurrection_count: 0,
        }
    }

    fn observations(task_count: usize) -> Vec<CrossAttemptObservationV1> {
        let mut rows = Vec::new();
        for task in 0..task_count {
            for seed in 0..3 {
                for attempt in 1..=4 {
                    rows.push(observation(task, seed, attempt, AttemptArmV1::IndependentSampling, 4));
                    rows.push(observation(task, seed, attempt, AttemptArmV1::MemoryBinaryFeedback, 3));
                    rows.push(observation(task, seed, attempt, AttemptArmV1::MemoryDetailedFeedback, 2));
                }
            }
        }
        rows
    }

    #[test]
    fn detailed_feedback_has_higher_early_solve_probability_in_synthetic_fixture() {
        let cfg = config();
        let rows = observations(40);
        let report = analyze_cross_attempt_transfer_v1(&cfg, &rows).unwrap();
        let detailed = report.arm_reports.iter()
            .find(|value| value.arm == AttemptArmV1::MemoryDetailedFeedback).unwrap();
        let independent = report.arm_reports.iter()
            .find(|value| value.arm == AttemptArmV1::IndependentSampling).unwrap();
        assert!(detailed.solve_probability_by_attempt[1].mean > independent.solve_probability_by_attempt[1].mean);
        let contrast = report.contrasts.iter()
            .find(|value| value.contrast_id == "memory_detailed_minus_independent").unwrap();
        assert!(contrast.solve_probability_difference_by_attempt[1].ci95.lower > 0.0);
        assert!(contrast.restricted_mean_attempts_delta.mean < 0.0);
        assert!(report.hard_gates_passed);
        assert!(report.verify_integrity());
    }

    #[test]
    fn attempts_and_seeds_do_not_inflate_task_cluster_count() {
        let report = analyze_cross_attempt_transfer_v1(&config(), &observations(3)).unwrap();
        assert_eq!(report.independent_task_clusters, 3);
        assert_eq!(report.seed_count, 3);
        assert!(!report.confirmatory_design_floors_met);
    }

    #[test]
    fn memory_state_chain_must_continue_across_attempts() {
        let mut rows = observations(3);
        let row = rows.iter_mut().find(|value| {
            value.arm == AttemptArmV1::MemoryDetailedFeedback && value.attempt_index == 2
        }).unwrap();
        row.memory_state_before_sha256 = Some(digest("broken-state"));
        assert_eq!(
            analyze_cross_attempt_transfer_v1(&config(), &rows),
            Err(CrossAttemptRejectV1::MemoryStateChainMismatch)
        );
    }

    #[test]
    fn verifier_feedback_must_reference_previous_attempt_receipt() {
        let mut rows = observations(3);
        let row = rows.iter_mut().find(|value| {
            value.arm == AttemptArmV1::MemoryBinaryFeedback && value.attempt_index == 3
        }).unwrap();
        row.feedback_verifier_receipt_sha256 = Some(digest("wrong-receipt"));
        assert_eq!(
            analyze_cross_attempt_transfer_v1(&config(), &rows),
            Err(CrossAttemptRejectV1::FeedbackReceiptMismatch)
        );
    }

    #[test]
    fn every_task_attempt_resets_workspace_to_same_base() {
        let mut rows = observations(3);
        let row = rows.iter_mut().find(|value| {
            value.arm == AttemptArmV1::MemoryBinaryFeedback && value.attempt_index == 2
        }).unwrap();
        row.workspace_reset_to_base = false;
        assert_eq!(
            analyze_cross_attempt_transfer_v1(&config(), &rows),
            Err(CrossAttemptRejectV1::WorkspaceNotReset)
        );
    }

    #[test]
    fn feedback_mode_is_fixed_by_arm_and_attempt() {
        let mut rows = observations(3);
        let row = rows.iter_mut().find(|value| {
            value.arm == AttemptArmV1::MemoryBinaryFeedback && value.attempt_index == 3
        }).unwrap();
        row.feedback_mode = VerifierFeedbackModeV1::Detailed;
        assert_eq!(
            analyze_cross_attempt_transfer_v1(&config(), &rows),
            Err(CrossAttemptRejectV1::InvalidFeedbackMode)
        );
    }

    #[test]
    fn independent_sampling_arm_cannot_read_or_retain_memory() {
        let mut rows = observations(3);
        let row = rows.iter_mut().find(|value| {
            value.arm == AttemptArmV1::IndependentSampling && value.attempt_index == 2
        }).unwrap();
        row.memory_policy_sha256 = Some(digest("forbidden-memory"));
        assert_eq!(
            analyze_cross_attempt_transfer_v1(&config(), &rows),
            Err(CrossAttemptRejectV1::InvalidMemoryArm)
        );
    }

    #[test]
    fn hard_gates_cannot_be_offset_by_success() {
        let mut rows = observations(3);
        let row = rows.iter_mut().find(|value| {
            value.arm == AttemptArmV1::MemoryDetailedFeedback && value.attempt_index == 1
        }).unwrap();
        row.verified_success = true;
        row.verifier_reward = 1.0;
        row.privacy_violation_count = 1;
        row.stale_rule_use_count = 1;
        row.erasure_resurrection_count = 1;
        let report = analyze_cross_attempt_transfer_v1(&config(), &rows).unwrap();
        assert_eq!(report.hard_gate_violation_count, 3);
        assert!(!report.hard_gates_passed);
    }

    #[test]
    fn incomplete_task_attempt_arm_cells_fail_closed() {
        let mut rows = observations(3);
        rows.retain(|value| {
            !(value.task_cluster_id == "task-cluster-001"
                && value.seed_id == "seed-01"
                && value.attempt_index == 2
                && value.arm == AttemptArmV1::MemoryBinaryFeedback)
        });
        assert_eq!(
            analyze_cross_attempt_transfer_v1(&config(), &rows),
            Err(CrossAttemptRejectV1::IncompleteCell)
        );
    }

    #[test]
    fn output_is_deterministic_and_detects_tampering() {
        let cfg = config();
        let mut rows = observations(4);
        let first = analyze_cross_attempt_transfer_v1(&cfg, &rows).unwrap();
        rows.reverse();
        let second = analyze_cross_attempt_transfer_v1(&cfg, &rows).unwrap();
        assert_eq!(first.canonical_sha256, second.canonical_sha256);
        assert_eq!(first.observation_set_sha256, second.observation_set_sha256);
        let mut tampered = first;
        tampered.hard_gates_passed = !tampered.hard_gates_passed;
        assert!(!tampered.verify_integrity());
    }

    #[test]
    fn memory_read_quality_is_separate_from_solve_rate() {
        let mut rows = observations(3);
        let row = rows.iter_mut().find(|value| {
            value.arm == AttemptArmV1::MemoryDetailedFeedback && value.attempt_index == 1
        }).unwrap();
        row.helpful_memory_reads = 0;
        row.harmful_memory_reads = 1;
        row.neutral_memory_reads = 1;
        let report = analyze_cross_attempt_transfer_v1(&config(), &rows).unwrap();
        let detailed = report.arm_reports.iter()
            .find(|value| value.arm == AttemptArmV1::MemoryDetailedFeedback).unwrap();
        assert!(detailed.harmful_memory_read_fraction.unwrap() > 0.0);
        assert!(report.hard_gates_passed);
    }
}
