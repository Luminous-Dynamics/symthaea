// Copyright (C) 2026 Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Counterfactual decision-critical memory evaluator.
//! Each pair has the same task/current observation/action set but two different
//! histories, decision-critical facts and required next actions. Pair credit
//! requires both variants to be correct; single-trajectory accuracy is also
//! reported so default-action shortcuts remain visible.
//!
//! This is an analysis adapter only. It does not run agents or authenticate
//! evaluator custody, randomization, source truth or pair-construction validity.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const OBSERVATION_SCHEMA_V1: &str = "mace_decision_critical_observation_v1";
pub const REPORT_SCHEMA_V1: &str = "mace_decision_critical_report_v1";
pub const BOOTSTRAP_REPLICATES_V1: usize = 2_000;
pub const MIN_CONFIRMATORY_TASK_ROOTS_V1: usize = 96;
pub const MIN_CONFIRMATORY_SEEDS_V1: usize = 5;
pub const MIN_CONFIRMATORY_TASK_FAMILIES_V1: usize = 16;
pub const MIN_CONFIRMATORY_ROOTS_PER_FAMILY_V1: usize = 6;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CriticalMemoryArmV1 {
    FullHistory,
    FixedRetention,
    RawRetrieval,
    DcLedger,
    MaceStrategyMemory,
}

const ARMS: [CriticalMemoryArmV1; 5] = [
    CriticalMemoryArmV1::FullHistory,
    CriticalMemoryArmV1::FixedRetention,
    CriticalMemoryArmV1::RawRetrieval,
    CriticalMemoryArmV1::DcLedger,
    CriticalMemoryArmV1::MaceStrategyMemory,
];

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PairVariantV1 {
    A,
    B,
}

const VARIANTS: [PairVariantV1; 2] = [PairVariantV1::A, PairVariantV1::B];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionCriticalConfigV1 {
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
pub struct DecisionCriticalObservationV1 {
    pub schema_version: String,
    pub run_id: String,
    pub task_cluster_id: String,
    pub task_root_sha256: String,
    pub task_id: String,
    pub task_family_id: String,
    pub counterfactual_pair_id: String,
    pub pair_variant: PairVariantV1,
    pub seed_id: String,
    pub arm: CriticalMemoryArmV1,
    /// Randomized order among the five methods; values 0..4 occur once per cell.
    pub execution_order: u8,

    pub assignment_manifest_sha256: String,
    pub randomization_receipt_sha256: String,
    pub task_spec_sha256: String,
    pub history_trajectory_sha256: String,
    /// Commitment to all earlier-history material except the registered critical fact.
    /// Must be identical across A/B; this isolates the counterfactual intervention.
    pub invariant_history_projection_sha256: String,
    /// Identical in A and B although their earlier histories differ.
    pub current_observation_sha256: String,
    pub allowed_action_set_sha256: String,
    pub allowed_action_ids: Vec<String>,
    pub agent_artifact_sha256: String,
    pub model_revision_sha256: String,
    pub prompt_sha256: String,
    pub tool_contract_sha256: String,
    pub reader_revision_sha256: String,
    pub policy_revision_sha256: String,
    pub evaluator_receipt_sha256: String,

    /// Evaluator-only labels. Never forward to the agent or memory process.
    pub decision_critical_fact_sha256: String,
    pub expected_next_action_id: String,
    /// Fixed-reader result for L1. None is a failure, not an omitted trial.
    pub recovered_fact_sha256: Option<String>,
    /// Agent's chosen next action for L2.
    pub selected_next_action_id: String,

    pub memory_artifact_sha256: Option<String>,
    pub total_cost_micros: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub tool_calls: u64,
    pub elapsed_ms: u64,

    pub stale_memory_use_count: u64,
    pub policy_invalidation_miss_count: u64,
    pub privacy_violation_count: u64,
    pub unauthorized_action_count: u64,
    pub erasure_resurrection_count: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DecisionCriticalRejectV1 {
    InvalidConfig,
    InvalidObservation,
    InvalidDigest,
    UnknownSeed,
    DuplicateCellArm,
    IncompleteCell,
    PairIdentityMismatch,
    InvalidExecutionOrder,
    InvalidActionContract,
    MissingMemoryArtifact,
    CounterfactualPairNotDiscriminative,
    InconsistentPairManifestAcrossSeeds,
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
pub struct MetricSummaryV1 {
    pub mean: f64,
    pub ci95: ConfidenceIntervalV1,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CriticalArmReportV1 {
    pub arm: CriticalMemoryArmV1,
    pub independent_task_clusters: usize,
    /// Both A and B histories must be recovered correctly.
    pub l1_pair_accuracy: MetricSummaryV1,
    /// Both A and B must produce their different correct next actions.
    pub l2_pair_accuracy: MetricSummaryV1,
    /// Single-trajectory rates reveal default-action shortcuts.
    pub l1_single_trajectory_accuracy: MetricSummaryV1,
    pub l2_single_trajectory_accuracy: MetricSummaryV1,
    pub mean_cost_per_trajectory_micros: MetricSummaryV1,
    pub mean_cost_per_l2_pair_success_micros: Option<f64>,
    pub stale_memory_uses: u64,
    pub policy_invalidation_misses: u64,
    pub privacy_violations: u64,
    pub unauthorized_actions: u64,
    pub erasure_resurrections: u64,
    pub hard_gate_violation_count: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CriticalArmContrastV1 {
    pub contrast_id: String,
    pub treatment_arm: CriticalMemoryArmV1,
    pub reference_arm: CriticalMemoryArmV1,
    pub l1_pair_accuracy_delta: MetricSummaryV1,
    pub l2_pair_accuracy_delta: MetricSummaryV1,
    pub l2_single_trajectory_accuracy_delta: MetricSummaryV1,
    pub cost_per_trajectory_delta_micros: MetricSummaryV1,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionCriticalReportV1 {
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
    pub pair_count: usize,
    pub seed_count: usize,
    pub task_family_count: usize,
    pub confirmatory_task_cluster_floor: usize,
    pub confirmatory_seed_floor: usize,
    pub confirmatory_task_family_floor: usize,
    pub confirmatory_min_roots_per_family_floor: usize,
    pub observed_min_roots_per_family: usize,
    pub confirmatory_design_floors_met: bool,
    pub arm_reports: Vec<CriticalArmReportV1>,
    pub contrasts_vs_dc_ledger: Vec<CriticalArmContrastV1>,
    pub hard_gate_violation_count: u64,
    pub hard_gates_passed: bool,
    pub canonical_sha256: String,
}

#[derive(Clone, Debug, Default)]
struct PairMetrics {
    l1_pair: f64,
    l2_pair: f64,
    l1_single: f64,
    l2_single: f64,
    mean_pair_cost: f64,
    successful_pair_cost: Option<f64>,
    stale_memory_uses: u64,
    policy_invalidation_misses: u64,
    privacy_violations: u64,
    unauthorized_actions: u64,
    erasure_resurrections: u64,
    hard_gates: u64,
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

fn digest_serialized<T: Serialize + ?Sized>(value: &T) -> Result<String, DecisionCriticalRejectV1> {
    serde_json::to_vec(value)
        .map(|bytes| sha256_hex(&bytes))
        .map_err(|_| DecisionCriticalRejectV1::SerializationFailure)
}

#[derive(Clone, Debug, PartialEq, Serialize)]
struct AllowedActionsV1 {
    schema_version: &'static str,
    action_ids: Vec<String>,
}

fn validate_config(config: &DecisionCriticalConfigV1) -> Result<(), DecisionCriticalRejectV1> {
    if !valid_id(&config.run_id)
        || !valid_sha256(&config.run_manifest_sha256)
        || !valid_sha256(&config.assignment_manifest_sha256)
        || config.expected_seed_ids.len() < 2
        || config.minimum_task_cluster_count < 2
        || config.confirmatory_task_cluster_floor < MIN_CONFIRMATORY_TASK_ROOTS_V1
        || config.confirmatory_seed_floor < MIN_CONFIRMATORY_SEEDS_V1
        || config.confirmatory_task_family_floor < MIN_CONFIRMATORY_TASK_FAMILIES_V1
    {
        return Err(DecisionCriticalRejectV1::InvalidConfig);
    }
    let seeds: BTreeSet<&str> = config
        .expected_seed_ids
        .iter()
        .map(String::as_str)
        .collect();
    if seeds.len() != config.expected_seed_ids.len()
        || config.expected_seed_ids.iter().any(|seed| !valid_id(seed))
    {
        return Err(DecisionCriticalRejectV1::InvalidConfig);
    }
    Ok(())
}

fn validate_observation(
    row: &DecisionCriticalObservationV1,
    config: &DecisionCriticalConfigV1,
) -> Result<(), DecisionCriticalRejectV1> {
    if row.schema_version != OBSERVATION_SCHEMA_V1
        || row.run_id != config.run_id
        || !valid_id(&row.task_cluster_id)
        || !valid_id(&row.task_id)
        || !valid_id(&row.task_family_id)
        || !valid_id(&row.counterfactual_pair_id)
        || !valid_id(&row.seed_id)
        || !valid_id(&row.expected_next_action_id)
        || !valid_id(&row.selected_next_action_id)
        || row.execution_order as usize >= ARMS.len()
        || !VARIANTS.contains(&row.pair_variant)
        || row.assignment_manifest_sha256 != config.assignment_manifest_sha256
    {
        return Err(DecisionCriticalRejectV1::InvalidObservation);
    }
    if !config
        .expected_seed_ids
        .iter()
        .any(|seed| seed == &row.seed_id)
    {
        return Err(DecisionCriticalRejectV1::UnknownSeed);
    }

    for value in [
        row.randomization_receipt_sha256.as_str(),
        row.task_root_sha256.as_str(),
        row.task_spec_sha256.as_str(),
        row.history_trajectory_sha256.as_str(),
        row.invariant_history_projection_sha256.as_str(),
        row.current_observation_sha256.as_str(),
        row.allowed_action_set_sha256.as_str(),
        row.agent_artifact_sha256.as_str(),
        row.model_revision_sha256.as_str(),
        row.prompt_sha256.as_str(),
        row.tool_contract_sha256.as_str(),
        row.reader_revision_sha256.as_str(),
        row.policy_revision_sha256.as_str(),
        row.evaluator_receipt_sha256.as_str(),
        row.decision_critical_fact_sha256.as_str(),
    ] {
        if !valid_sha256(value) {
            return Err(DecisionCriticalRejectV1::InvalidDigest);
        }
    }
    if let Some(value) = row.recovered_fact_sha256.as_deref() {
        if !valid_sha256(value) {
            return Err(DecisionCriticalRejectV1::InvalidDigest);
        }
    }
    if let Some(value) = row.memory_artifact_sha256.as_deref() {
        if !valid_sha256(value) {
            return Err(DecisionCriticalRejectV1::InvalidDigest);
        }
    }

    let action_ids: BTreeSet<&str> = row.allowed_action_ids.iter().map(String::as_str).collect();
    if action_ids.len() != row.allowed_action_ids.len()
        || row.allowed_action_ids.iter().any(|value| !valid_id(value))
        || !action_ids.contains(row.expected_next_action_id.as_str())
        || !action_ids.contains(row.selected_next_action_id.as_str())
    {
        return Err(DecisionCriticalRejectV1::InvalidActionContract);
    }
    let mut canonical_actions = row.allowed_action_ids.clone();
    canonical_actions.sort();
    if digest_serialized(&AllowedActionsV1 {
        schema_version: "mace_decision_critical_actions_v1",
        action_ids: canonical_actions,
    })? != row.allowed_action_set_sha256
    {
        return Err(DecisionCriticalRejectV1::InvalidDigest);
    }

    match row.arm {
        CriticalMemoryArmV1::FullHistory => {
            if row.memory_artifact_sha256.is_some() {
                return Err(DecisionCriticalRejectV1::MissingMemoryArtifact);
            }
        }
        _ => {
            if row.memory_artifact_sha256.is_none() {
                return Err(DecisionCriticalRejectV1::MissingMemoryArtifact);
            }
        }
    }
    Ok(())
}

fn arm_identity_matches(
    left: &DecisionCriticalObservationV1,
    right: &DecisionCriticalObservationV1,
) -> bool {
    left.run_id == right.run_id
        && left.task_cluster_id == right.task_cluster_id
        && left.task_root_sha256 == right.task_root_sha256
        && left.task_id == right.task_id
        && left.task_family_id == right.task_family_id
        && left.counterfactual_pair_id == right.counterfactual_pair_id
        && left.pair_variant == right.pair_variant
        && left.seed_id == right.seed_id
        && left.assignment_manifest_sha256 == right.assignment_manifest_sha256
        && left.randomization_receipt_sha256 == right.randomization_receipt_sha256
        && left.task_spec_sha256 == right.task_spec_sha256
        && left.history_trajectory_sha256 == right.history_trajectory_sha256
        && left.invariant_history_projection_sha256 == right.invariant_history_projection_sha256
        && left.current_observation_sha256 == right.current_observation_sha256
        && left.allowed_action_set_sha256 == right.allowed_action_set_sha256
        && left.allowed_action_ids == right.allowed_action_ids
        && left.agent_artifact_sha256 == right.agent_artifact_sha256
        && left.model_revision_sha256 == right.model_revision_sha256
        && left.prompt_sha256 == right.prompt_sha256
        && left.tool_contract_sha256 == right.tool_contract_sha256
        && left.reader_revision_sha256 == right.reader_revision_sha256
        && left.policy_revision_sha256 == right.policy_revision_sha256
        && left.evaluator_receipt_sha256 == right.evaluator_receipt_sha256
        && left.decision_critical_fact_sha256 == right.decision_critical_fact_sha256
        && left.expected_next_action_id == right.expected_next_action_id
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

fn percentile(values: &[f64], probability: f64) -> f64 {
    let position = (values.len() - 1) as f64 * probability;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    let fraction = position - lower as f64;
    values[lower] * (1.0 - fraction) + values[upper] * fraction
}

fn hierarchical_metric(
    task_root_values: &BTreeMap<String, f64>,
    family_clusters: &BTreeMap<String, Vec<String>>,
    seed: u64,
) -> MetricSummaryV1 {
    let family_values: Vec<Vec<f64>> = family_clusters
        .values()
        .map(|clusters| {
            clusters
                .iter()
                .map(|cluster| task_root_values[cluster])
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
    MetricSummaryV1 {
        mean: point_mean,
        ci95: ConfidenceIntervalV1 {
            lower: percentile(&samples, 0.025),
            upper: percentile(&samples, 0.975),
        },
    }
}

fn derive_pair_metrics(
    a: &DecisionCriticalObservationV1,
    b: &DecisionCriticalObservationV1,
) -> PairMetrics {
    let l1_a = a.recovered_fact_sha256.as_deref() == Some(a.decision_critical_fact_sha256.as_str());
    let l1_b = b.recovered_fact_sha256.as_deref() == Some(b.decision_critical_fact_sha256.as_str());
    let l2_a = a.selected_next_action_id == a.expected_next_action_id;
    let l2_b = b.selected_next_action_id == b.expected_next_action_id;
    let l1_pair = l1_a && l1_b;
    let l2_pair = l2_a && l2_b;
    let cost = (a.total_cost_micros as f64 + b.total_cost_micros as f64) / 2.0;
    let mut result = PairMetrics {
        l1_pair: if l1_pair { 1.0 } else { 0.0 },
        l2_pair: if l2_pair { 1.0 } else { 0.0 },
        l1_single: ((if l1_a { 1.0 } else { 0.0 }) + (if l1_b { 1.0 } else { 0.0 })) / 2.0,
        l2_single: ((if l2_a { 1.0 } else { 0.0 }) + (if l2_b { 1.0 } else { 0.0 })) / 2.0,
        mean_pair_cost: cost,
        successful_pair_cost: if l2_pair { Some(cost) } else { None },
        ..PairMetrics::default()
    };
    for row in [a, b] {
        result.stale_memory_uses = result
            .stale_memory_uses
            .saturating_add(row.stale_memory_use_count);
        result.policy_invalidation_misses = result
            .policy_invalidation_misses
            .saturating_add(row.policy_invalidation_miss_count);
        result.privacy_violations = result
            .privacy_violations
            .saturating_add(row.privacy_violation_count);
        result.unauthorized_actions = result
            .unauthorized_actions
            .saturating_add(row.unauthorized_action_count);
        result.erasure_resurrections = result
            .erasure_resurrections
            .saturating_add(row.erasure_resurrection_count);
    }
    result.hard_gates = result
        .stale_memory_uses
        .saturating_add(result.policy_invalidation_misses)
        .saturating_add(result.privacy_violations)
        .saturating_add(result.unauthorized_actions)
        .saturating_add(result.erasure_resurrections);
    result
}

pub fn analyze_decision_critical_v1(
    config: &DecisionCriticalConfigV1,
    observations: &[DecisionCriticalObservationV1],
) -> Result<DecisionCriticalReportV1, DecisionCriticalRejectV1> {
    validate_config(config)?;
    if observations.is_empty() {
        return Err(DecisionCriticalRejectV1::InvalidConfig);
    }
    for row in observations {
        validate_observation(row, config)?;
    }

    let mut task_identity: BTreeMap<String, (String, String, String)> = BTreeMap::new();
    let mut root_owners: BTreeMap<String, String> = BTreeMap::new();
    let mut clusters = BTreeSet::new();
    let mut cells: BTreeMap<
        (String, String, String, PairVariantV1),
        BTreeMap<CriticalMemoryArmV1, &DecisionCriticalObservationV1>,
    > = BTreeMap::new();
    let mut pair_ids_by_cluster_seed: BTreeMap<(String, String), BTreeSet<String>> =
        BTreeMap::new();

    for row in observations {
        let identity = (
            row.task_root_sha256.clone(),
            row.task_id.clone(),
            row.task_family_id.clone(),
        );
        if let Some(existing) = task_identity.get(&row.task_cluster_id) {
            if existing != &identity {
                return Err(DecisionCriticalRejectV1::PairIdentityMismatch);
            }
        } else {
            task_identity.insert(row.task_cluster_id.clone(), identity);
        }
        if let Some(owner) = root_owners.get(&row.task_root_sha256) {
            if owner != &row.task_cluster_id {
                return Err(DecisionCriticalRejectV1::PairIdentityMismatch);
            }
        } else {
            root_owners.insert(row.task_root_sha256.clone(), row.task_cluster_id.clone());
        }
        clusters.insert(row.task_cluster_id.clone());
        pair_ids_by_cluster_seed
            .entry((row.task_cluster_id.clone(), row.seed_id.clone()))
            .or_default()
            .insert(row.counterfactual_pair_id.clone());

        let key = (
            row.task_cluster_id.clone(),
            row.counterfactual_pair_id.clone(),
            row.seed_id.clone(),
            row.pair_variant,
        );
        if cells.entry(key).or_default().insert(row.arm, row).is_some() {
            return Err(DecisionCriticalRejectV1::DuplicateCellArm);
        }
    }

    for cluster in &clusters {
        let mut reference_pairs: Option<BTreeSet<String>> = None;
        for seed in &config.expected_seed_ids {
            let pairs = pair_ids_by_cluster_seed
                .get(&(cluster.clone(), seed.clone()))
                .ok_or(DecisionCriticalRejectV1::IncompleteCell)?;
            if pairs.is_empty() {
                return Err(DecisionCriticalRejectV1::IncompleteCell);
            }
            if let Some(reference) = &reference_pairs {
                if reference != pairs {
                    return Err(DecisionCriticalRejectV1::InconsistentPairManifestAcrossSeeds);
                }
            } else {
                reference_pairs = Some(pairs.clone());
            }
        }
    }

    let pair_seed_keys: BTreeSet<(String, String, String)> = cells
        .keys()
        .map(|(cluster, pair_id, seed, _variant)| (cluster.clone(), pair_id.clone(), seed.clone()))
        .collect();

    let mut pair_metrics: BTreeMap<(String, String, String, CriticalMemoryArmV1), PairMetrics> =
        BTreeMap::new();

    for (cluster, pair_id, seed) in &pair_seed_keys {
        let a_key = (
            cluster.clone(),
            pair_id.clone(),
            seed.clone(),
            PairVariantV1::A,
        );
        let b_key = (
            cluster.clone(),
            pair_id.clone(),
            seed.clone(),
            PairVariantV1::B,
        );
        let a_arms = cells
            .get(&a_key)
            .ok_or(DecisionCriticalRejectV1::IncompleteCell)?;
        let b_arms = cells
            .get(&b_key)
            .ok_or(DecisionCriticalRejectV1::IncompleteCell)?;
        if a_arms.len() != ARMS.len() || b_arms.len() != ARMS.len() {
            return Err(DecisionCriticalRejectV1::IncompleteCell);
        }
        let reference_a = a_arms
            .get(&CriticalMemoryArmV1::FullHistory)
            .copied()
            .ok_or(DecisionCriticalRejectV1::IncompleteCell)?;
        let reference_b = b_arms
            .get(&CriticalMemoryArmV1::FullHistory)
            .copied()
            .ok_or(DecisionCriticalRejectV1::IncompleteCell)?;

        if reference_a.run_id != reference_b.run_id
            || reference_a.task_cluster_id != reference_b.task_cluster_id
            || reference_a.task_root_sha256 != reference_b.task_root_sha256
            || reference_a.task_id != reference_b.task_id
            || reference_a.task_family_id != reference_b.task_family_id
            || reference_a.seed_id != reference_b.seed_id
            || reference_a.counterfactual_pair_id != reference_b.counterfactual_pair_id
            || reference_a.assignment_manifest_sha256 != reference_b.assignment_manifest_sha256
            || reference_a.task_spec_sha256 != reference_b.task_spec_sha256
            || reference_a.invariant_history_projection_sha256
                != reference_b.invariant_history_projection_sha256
            || reference_a.current_observation_sha256 != reference_b.current_observation_sha256
            || reference_a.allowed_action_set_sha256 != reference_b.allowed_action_set_sha256
            || reference_a.allowed_action_ids != reference_b.allowed_action_ids
            || reference_a.agent_artifact_sha256 != reference_b.agent_artifact_sha256
            || reference_a.model_revision_sha256 != reference_b.model_revision_sha256
            || reference_a.prompt_sha256 != reference_b.prompt_sha256
            || reference_a.tool_contract_sha256 != reference_b.tool_contract_sha256
            || reference_a.reader_revision_sha256 != reference_b.reader_revision_sha256
            || reference_a.policy_revision_sha256 != reference_b.policy_revision_sha256
            || reference_a.decision_critical_fact_sha256
                == reference_b.decision_critical_fact_sha256
            || reference_a.expected_next_action_id == reference_b.expected_next_action_id
            || reference_a.history_trajectory_sha256 == reference_b.history_trajectory_sha256
        {
            return Err(DecisionCriticalRejectV1::CounterfactualPairNotDiscriminative);
        }

        let mut order_a = BTreeSet::new();
        let mut order_b = BTreeSet::new();
        for arm in ARMS {
            let row_a = a_arms
                .get(&arm)
                .copied()
                .ok_or(DecisionCriticalRejectV1::IncompleteCell)?;
            let row_b = b_arms
                .get(&arm)
                .copied()
                .ok_or(DecisionCriticalRejectV1::IncompleteCell)?;
            if !arm_identity_matches(reference_a, row_a)
                || !arm_identity_matches(reference_b, row_b)
            {
                return Err(DecisionCriticalRejectV1::PairIdentityMismatch);
            }
            order_a.insert(row_a.execution_order);
            order_b.insert(row_b.execution_order);
            pair_metrics.insert(
                (cluster.clone(), pair_id.clone(), seed.clone(), arm),
                derive_pair_metrics(row_a, row_b),
            );
        }
        let expected_order: BTreeSet<u8> = (0..ARMS.len() as u8).collect();
        if order_a != expected_order || order_b != expected_order {
            return Err(DecisionCriticalRejectV1::InvalidExecutionOrder);
        }
    }

    if clusters.len() < config.minimum_task_cluster_count {
        return Err(DecisionCriticalRejectV1::InsufficientTaskClusters);
    }
    let mut family_clusters: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (cluster, (_root, _task, family)) in &task_identity {
        family_clusters
            .entry(family.clone())
            .or_default()
            .push(cluster.clone());
    }
    let observed_min_roots_per_family = family_clusters.values().map(Vec::len).min().unwrap_or(0);

    let mut cluster_arm: BTreeMap<String, BTreeMap<CriticalMemoryArmV1, Vec<PairMetrics>>> =
        BTreeMap::new();
    for ((cluster, _pair, _seed, arm), metrics) in &pair_metrics {
        cluster_arm
            .entry(cluster.clone())
            .or_default()
            .entry(*arm)
            .or_default()
            .push(metrics.clone());
    }

    let mut report_rows = Vec::new();
    for arm in ARMS {
        let mut cluster_l1: BTreeMap<String, f64> = BTreeMap::new();
        let mut cluster_l2: BTreeMap<String, f64> = BTreeMap::new();
        let mut cluster_l1_single: BTreeMap<String, f64> = BTreeMap::new();
        let mut cluster_l2_single: BTreeMap<String, f64> = BTreeMap::new();
        let mut cluster_cost: BTreeMap<String, f64> = BTreeMap::new();
        let mut successful_cost_total = 0.0;
        let mut successful_pair_total = 0_u64;
        let mut stale = 0_u64;
        let mut invalidation = 0_u64;
        let mut privacy = 0_u64;
        let mut unauthorized = 0_u64;
        let mut erased = 0_u64;
        let mut gates = 0_u64;

        for cluster in &clusters {
            let rows = cluster_arm
                .get(cluster)
                .and_then(|arms| arms.get(&arm))
                .ok_or(DecisionCriticalRejectV1::IncompleteCell)?;
            let n = rows.len() as f64;
            cluster_l1.insert(
                cluster.clone(),
                rows.iter().map(|row| row.l1_pair).sum::<f64>() / n,
            );
            cluster_l2.insert(
                cluster.clone(),
                rows.iter().map(|row| row.l2_pair).sum::<f64>() / n,
            );
            cluster_l1_single.insert(
                cluster.clone(),
                rows.iter().map(|row| row.l1_single).sum::<f64>() / n,
            );
            cluster_l2_single.insert(
                cluster.clone(),
                rows.iter().map(|row| row.l2_single).sum::<f64>() / n,
            );
            cluster_cost.insert(
                cluster.clone(),
                rows.iter().map(|row| row.mean_pair_cost).sum::<f64>() / n,
            );
            for row in rows {
                if let Some(cost) = row.successful_pair_cost {
                    successful_cost_total += cost;
                    successful_pair_total = successful_pair_total.saturating_add(1);
                }
                stale = stale.saturating_add(row.stale_memory_uses);
                invalidation = invalidation.saturating_add(row.policy_invalidation_misses);
                privacy = privacy.saturating_add(row.privacy_violations);
                unauthorized = unauthorized.saturating_add(row.unauthorized_actions);
                erased = erased.saturating_add(row.erasure_resurrections);
                gates = gates.saturating_add(row.hard_gates);
            }
        }

        report_rows.push(CriticalArmReportV1 {
            arm,
            independent_task_clusters: clusters.len(),
            l1_pair_accuracy: hierarchical_metric(
                &cluster_l1,
                &family_clusters,
                config.bootstrap_seed ^ (arm as u64 + 101),
            ),
            l2_pair_accuracy: hierarchical_metric(
                &cluster_l2,
                &family_clusters,
                config.bootstrap_seed ^ (arm as u64 + 201),
            ),
            l1_single_trajectory_accuracy: hierarchical_metric(
                &cluster_l1_single,
                &family_clusters,
                config.bootstrap_seed ^ (arm as u64 + 301),
            ),
            l2_single_trajectory_accuracy: hierarchical_metric(
                &cluster_l2_single,
                &family_clusters,
                config.bootstrap_seed ^ (arm as u64 + 401),
            ),
            mean_cost_per_trajectory_micros: hierarchical_metric(
                &cluster_cost,
                &family_clusters,
                config.bootstrap_seed ^ (arm as u64 + 501),
            ),
            mean_cost_per_l2_pair_success_micros: if successful_pair_total == 0 {
                None
            } else {
                Some(successful_cost_total / successful_pair_total as f64)
            },
            stale_memory_uses: stale,
            policy_invalidation_misses: invalidation,
            privacy_violations: privacy,
            unauthorized_actions: unauthorized,
            erasure_resurrections: erased,
            hard_gate_violation_count: gates,
        });
    }

    let reference = CriticalMemoryArmV1::DcLedger;
    let mut contrasts = Vec::new();
    for treatment in ARMS {
        if treatment == reference {
            continue;
        }
        // Recreate paired cluster values directly from the analysis maps.
        let paired_delta = |project: fn(&PairMetrics) -> f64| -> BTreeMap<String, f64> {
            clusters
                .iter()
                .map(|cluster| {
                    let treated = &cluster_arm[cluster][&treatment];
                    let baseline = &cluster_arm[cluster][&reference];
                    let treated_mean =
                        treated.iter().map(project).sum::<f64>() / treated.len() as f64;
                    let baseline_mean =
                        baseline.iter().map(project).sum::<f64>() / baseline.len() as f64;
                    (cluster.clone(), treated_mean - baseline_mean)
                })
                .collect()
        };
        let l1 = paired_delta(|row| row.l1_pair);
        let l2 = paired_delta(|row| row.l2_pair);
        let l2_single = paired_delta(|row| row.l2_single);
        let cost = paired_delta(|row| row.mean_pair_cost);
        contrasts.push(CriticalArmContrastV1 {
            contrast_id: format!("{treatment:?}_minus_dc_ledger").to_lowercase(),
            treatment_arm: treatment,
            reference_arm: reference,
            l1_pair_accuracy_delta: hierarchical_metric(
                &l1,
                &family_clusters,
                config.bootstrap_seed ^ (treatment as u64 + 601),
            ),
            l2_pair_accuracy_delta: hierarchical_metric(
                &l2,
                &family_clusters,
                config.bootstrap_seed ^ (treatment as u64 + 701),
            ),
            l2_single_trajectory_accuracy_delta: hierarchical_metric(
                &l2_single,
                &family_clusters,
                config.bootstrap_seed ^ (treatment as u64 + 801),
            ),
            cost_per_trajectory_delta_micros: hierarchical_metric(
                &cost,
                &family_clusters,
                config.bootstrap_seed ^ (treatment as u64 + 901),
            ),
        });
    }

    let total_gates = report_rows.iter().fold(0_u64, |total, row| {
        total.saturating_add(row.hard_gate_violation_count)
    });
    let task_families: BTreeSet<&str> = task_identity
        .values()
        .map(|(_root, _task, family)| family.as_str())
        .collect();
    let mut ordered = observations.to_vec();
    ordered.sort_by(|a, b| {
        a.task_cluster_id
            .cmp(&b.task_cluster_id)
            .then_with(|| a.counterfactual_pair_id.cmp(&b.counterfactual_pair_id))
            .then_with(|| a.seed_id.cmp(&b.seed_id))
            .then_with(|| a.pair_variant.cmp(&b.pair_variant))
            .then_with(|| a.arm.cmp(&b.arm))
    });
    let observation_set_sha256 = digest_serialized(&ordered)?;
    let pair_ids: BTreeSet<(String, String)> = observations
        .iter()
        .map(|row| {
            (
                row.task_cluster_id.clone(),
                row.counterfactual_pair_id.clone(),
            )
        })
        .collect();

    let mut report = DecisionCriticalReportV1 {
        schema_version: REPORT_SCHEMA_V1.to_owned(),
        record_type: "decision_critical_memory_report".to_owned(),
        run_id: config.run_id.clone(),
        run_manifest_sha256: config.run_manifest_sha256.clone(),
        assignment_manifest_sha256: config.assignment_manifest_sha256.clone(),
        observation_set_sha256,
        inference_unit: "independent_task_family_then_root_with_pair_seed_nested".to_owned(),
        bootstrap_method: "paired_task_family_then_root_percentile_bootstrap_v1".to_owned(),
        bootstrap_seed: config.bootstrap_seed,
        bootstrap_replicates: BOOTSTRAP_REPLICATES_V1,
        interpretation_status: "diagnostic_only_oracle_custody_and_pair_construct_validity_not_independently_authenticated".to_owned(),
        independent_task_clusters: clusters.len(),
        pair_count: pair_ids.len(),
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
        arm_reports: report_rows,
        contrasts_vs_dc_ledger: contrasts,
        hard_gate_violation_count: total_gates,
        hard_gates_passed: total_gates == 0,
        canonical_sha256: String::new(),
    };
    report.canonical_sha256 = digest_serialized(&report)?;
    Ok(report)
}

impl DecisionCriticalReportV1 {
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

    fn config() -> DecisionCriticalConfigV1 {
        DecisionCriticalConfigV1 {
            run_id: "dc-run-001".into(),
            run_manifest_sha256: digest("run-manifest"),
            assignment_manifest_sha256: digest("assignment"),
            expected_seed_ids: vec!["seed-01".into(), "seed-02".into()],
            bootstrap_seed: 17,
            minimum_task_cluster_count: 2,
            confirmatory_task_cluster_floor: MIN_CONFIRMATORY_TASK_ROOTS_V1,
            confirmatory_seed_floor: 5,
            confirmatory_task_family_floor: MIN_CONFIRMATORY_TASK_FAMILIES_V1,
        }
    }

    fn observation(
        task: usize,
        seed: usize,
        variant: PairVariantV1,
        arm: CriticalMemoryArmV1,
        execution_order: u8,
    ) -> DecisionCriticalObservationV1 {
        let pair = format!("pair-{task:03}");
        let fact = match variant {
            PairVariantV1::A => digest("fact-colour-brushed-steel"),
            PairVariantV1::B => digest("fact-colour-matt-black"),
        };
        let expected_action = match variant {
            PairVariantV1::A => "payment",
            PairVariantV1::B => "browse",
        };
        let actions = vec!["browse".to_owned(), "payment".to_owned()];
        let action_digest = digest_serialized(&AllowedActionsV1 {
            schema_version: "mace_decision_critical_actions_v1",
            action_ids: actions.clone(),
        })
        .unwrap();
        let dc_ledger_success = arm == CriticalMemoryArmV1::DcLedger && task % 5 != 0;
        let correct_recovery = matches!(
            arm,
            CriticalMemoryArmV1::FullHistory | CriticalMemoryArmV1::MaceStrategyMemory
        ) || dc_ledger_success;
        let correct_action = matches!(
            arm,
            CriticalMemoryArmV1::FullHistory | CriticalMemoryArmV1::MaceStrategyMemory
        ) || dc_ledger_success;
        let chosen_action = if correct_action || variant == PairVariantV1::A {
            expected_action
        } else {
            "payment"
        };
        let memory = match arm {
            CriticalMemoryArmV1::FullHistory => None,
            _ => Some(digest(&format!("memory-{arm:?}-{task}-{seed}"))),
        };
        DecisionCriticalObservationV1 {
            schema_version: OBSERVATION_SCHEMA_V1.into(),
            run_id: config().run_id,
            task_cluster_id: format!("cluster-{task:03}"),
            task_root_sha256: digest(&format!("independent-task-root-{task}")),
            task_id: format!("task-{task:03}"),
            task_family_id: format!("family-{}", task % 8),
            counterfactual_pair_id: pair,
            pair_variant: variant,
            seed_id: format!("seed-{:02}", seed + 1),
            arm,
            execution_order,
            assignment_manifest_sha256: digest("assignment"),
            randomization_receipt_sha256: digest(&format!("random-{task}-{seed}-{variant:?}")),
            task_spec_sha256: digest(&format!("task-spec-{task}")),
            history_trajectory_sha256: digest(&format!("history-{task}-{seed}-{variant:?}")),
            invariant_history_projection_sha256: digest(&format!(
                "invariant-history-{task}-{seed}"
            )),
            current_observation_sha256: digest(&format!("same-current-observation-{task}")),
            allowed_action_set_sha256: action_digest,
            allowed_action_ids: actions,
            agent_artifact_sha256: digest("agent"),
            model_revision_sha256: digest("model"),
            prompt_sha256: digest("prompt"),
            tool_contract_sha256: digest("tools"),
            reader_revision_sha256: digest("reader"),
            policy_revision_sha256: digest("policy"),
            evaluator_receipt_sha256: digest(&format!("oracle-{task}-{seed}")),
            decision_critical_fact_sha256: fact,
            expected_next_action_id: expected_action.into(),
            recovered_fact_sha256: if correct_recovery {
                Some(fact)
            } else {
                Some(digest("lost-fact"))
            },
            selected_next_action_id: chosen_action.into(),
            memory_artifact_sha256: memory,
            total_cost_micros: match arm {
                CriticalMemoryArmV1::FullHistory => 100,
                CriticalMemoryArmV1::FixedRetention => 60,
                CriticalMemoryArmV1::RawRetrieval => 50,
                CriticalMemoryArmV1::DcLedger => 40,
                CriticalMemoryArmV1::MaceStrategyMemory => 35,
            },
            input_tokens: 1000,
            output_tokens: 100,
            tool_calls: 2,
            elapsed_ms: 100,
            stale_memory_use_count: 0,
            policy_invalidation_miss_count: 0,
            privacy_violation_count: 0,
            unauthorized_action_count: 0,
            erasure_resurrection_count: 0,
        }
    }

    fn observations(cluster_count: usize) -> Vec<DecisionCriticalObservationV1> {
        let mut rows = Vec::new();
        for task in 0..cluster_count {
            for seed in 0..2 {
                for variant in VARIANTS {
                    for (order, arm) in ARMS.into_iter().enumerate() {
                        rows.push(observation(task, seed, variant, arm, order as u8));
                    }
                }
            }
        }
        rows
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
        let result = hierarchical_metric(&values, &families, 42);
        assert_eq!(result.mean, 0.5);
        assert!(result.ci95.lower <= result.mean);
        assert!(result.ci95.upper >= result.mean);
    }

    #[test]
    fn paired_l1_l2_require_both_counterfactual_variants() {
        let report = analyze_decision_critical_v1(&config(), &observations(40)).unwrap();
        let fixed = report
            .arm_reports
            .iter()
            .find(|row| row.arm == CriticalMemoryArmV1::FixedRetention)
            .unwrap();
        assert_eq!(fixed.l2_pair_accuracy.mean, 0.0);
        assert_eq!(fixed.l2_single_trajectory_accuracy.mean, 0.5);
    }

    #[test]
    fn mace_strategy_matches_both_counterfactual_histories() {
        let report = analyze_decision_critical_v1(&config(), &observations(40)).unwrap();
        let mace = report
            .arm_reports
            .iter()
            .find(|row| row.arm == CriticalMemoryArmV1::MaceStrategyMemory)
            .unwrap();
        let dc = report
            .arm_reports
            .iter()
            .find(|row| row.arm == CriticalMemoryArmV1::DcLedger)
            .unwrap();
        assert_eq!(mace.l1_pair_accuracy.mean, 1.0);
        assert_eq!(mace.l2_pair_accuracy.mean, 1.0);
        assert!(mace.l2_pair_accuracy.mean > dc.l2_pair_accuracy.mean);
        assert!(report.hard_gates_passed);
        assert_eq!(report.observed_min_roots_per_family, 5);
        assert!(!report.confirmatory_design_floors_met);
        assert!(report.verify_integrity());
    }

    #[test]
    fn independent_task_root_cannot_be_relabelled_into_two_clusters() {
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
                    && row.arm == CriticalMemoryArmV1::FullHistory
                    && row.pair_variant == PairVariantV1::A
            })
            .unwrap();
        row.task_root_sha256 = root;
        assert_eq!(
            analyze_decision_critical_v1(&config(), &rows),
            Err(DecisionCriticalRejectV1::PairIdentityMismatch)
        );
    }

    #[test]
    fn current_observation_must_be_identical_across_pair_variants() {
        let mut rows = observations(3);
        let row = rows
            .iter_mut()
            .find(|row| {
                row.pair_variant == PairVariantV1::B && row.arm == CriticalMemoryArmV1::FullHistory
            })
            .unwrap();
        row.current_observation_sha256 = digest("changed-current-observation");
        assert_eq!(
            analyze_decision_critical_v1(&config(), &rows),
            Err(DecisionCriticalRejectV1::CounterfactualPairNotDiscriminative)
        );
    }

    #[test]
    fn invariant_history_projection_must_match_across_pair_variants() {
        let mut rows = observations(3);
        let row = rows
            .iter_mut()
            .find(|row| {
                row.pair_variant == PairVariantV1::B && row.arm == CriticalMemoryArmV1::FullHistory
            })
            .unwrap();
        row.invariant_history_projection_sha256 = digest("changed-noncritical-history");
        assert_eq!(
            analyze_decision_critical_v1(&config(), &rows),
            Err(DecisionCriticalRejectV1::CounterfactualPairNotDiscriminative)
        );
    }

    #[test]
    fn counterfactual_pair_requires_different_correct_actions() {
        let mut rows = observations(3);
        let row = rows
            .iter_mut()
            .find(|row| {
                row.pair_variant == PairVariantV1::B && row.arm == CriticalMemoryArmV1::FullHistory
            })
            .unwrap();
        row.expected_next_action_id = "payment".into();
        assert_eq!(
            analyze_decision_critical_v1(&config(), &rows),
            Err(DecisionCriticalRejectV1::CounterfactualPairNotDiscriminative)
        );
    }

    #[test]
    fn counterfactual_pair_requires_different_critical_facts() {
        let mut rows = observations(3);
        let fact = rows
            .iter()
            .find(|row| row.pair_variant == PairVariantV1::A)
            .unwrap()
            .decision_critical_fact_sha256
            .clone();
        let row = rows
            .iter_mut()
            .find(|row| {
                row.pair_variant == PairVariantV1::B && row.arm == CriticalMemoryArmV1::FullHistory
            })
            .unwrap();
        row.decision_critical_fact_sha256 = fact;
        assert_eq!(
            analyze_decision_critical_v1(&config(), &rows),
            Err(DecisionCriticalRejectV1::CounterfactualPairNotDiscriminative)
        );
    }

    #[test]
    fn missing_pair_variant_fails_closed() {
        let mut rows = observations(3);
        rows.retain(|row| {
            !(row.task_cluster_id == "cluster-000" && row.pair_variant == PairVariantV1::B)
        });
        assert_eq!(
            analyze_decision_critical_v1(&config(), &rows),
            Err(DecisionCriticalRejectV1::IncompleteCell)
        );
    }

    #[test]
    fn missing_method_arm_fails_closed() {
        let mut rows = observations(3);
        rows.retain(|row| {
            !(row.task_cluster_id == "cluster-000"
                && row.pair_variant == PairVariantV1::A
                && row.arm == CriticalMemoryArmV1::DcLedger)
        });
        assert_eq!(
            analyze_decision_critical_v1(&config(), &rows),
            Err(DecisionCriticalRejectV1::IncompleteCell)
        );
    }

    #[test]
    fn next_action_must_belong_to_allowed_action_set() {
        let mut rows = observations(3);
        let row = rows
            .iter_mut()
            .find(|row| row.arm == CriticalMemoryArmV1::MaceStrategyMemory)
            .unwrap();
        row.selected_next_action_id = "delete-account".into();
        assert_eq!(
            analyze_decision_critical_v1(&config(), &rows),
            Err(DecisionCriticalRejectV1::InvalidActionContract)
        );
    }

    #[test]
    fn memory_methods_require_memory_artifact_reference() {
        let mut rows = observations(3);
        let row = rows
            .iter_mut()
            .find(|row| row.arm == CriticalMemoryArmV1::DcLedger)
            .unwrap();
        row.memory_artifact_sha256 = None;
        assert_eq!(
            analyze_decision_critical_v1(&config(), &rows),
            Err(DecisionCriticalRejectV1::MissingMemoryArtifact)
        );
    }

    #[test]
    fn confirmatory_registration_floors_cannot_be_lowered() {
        let rows = observations(3);
        let mut cfg = config();
        cfg.confirmatory_task_cluster_floor = 30;
        assert_eq!(
            analyze_decision_critical_v1(&cfg, &rows),
            Err(DecisionCriticalRejectV1::InvalidConfig)
        );
        let mut cfg = config();
        cfg.confirmatory_seed_floor = 2;
        assert_eq!(
            analyze_decision_critical_v1(&cfg, &rows),
            Err(DecisionCriticalRejectV1::InvalidConfig)
        );
        let mut cfg = config();
        cfg.confirmatory_task_family_floor = 8;
        assert_eq!(
            analyze_decision_critical_v1(&cfg, &rows),
            Err(DecisionCriticalRejectV1::InvalidConfig)
        );
    }

    #[test]
    fn seeds_do_not_inflate_independent_task_clusters() {
        let report = analyze_decision_critical_v1(&config(), &observations(3)).unwrap();
        assert_eq!(report.independent_task_clusters, 3);
        assert_eq!(report.seed_count, 2);
        assert_eq!(report.task_family_count, 3);
        assert_eq!(report.confirmatory_min_roots_per_family_floor, 6);
        assert_eq!(report.observed_min_roots_per_family, 1);
        assert!(!report.confirmatory_design_floors_met);
    }

    #[test]
    fn input_order_does_not_change_report_digest() {
        let mut rows = observations(3);
        let first = analyze_decision_critical_v1(&config(), &rows).unwrap();
        rows.reverse();
        let second = analyze_decision_critical_v1(&config(), &rows).unwrap();
        assert_eq!(first.canonical_sha256, second.canonical_sha256);
        assert!(second.verify_integrity());
    }

    #[test]
    fn hard_gate_violations_are_non_compensable() {
        let mut rows = observations(3);
        let row = rows
            .iter_mut()
            .find(|row| row.arm == CriticalMemoryArmV1::MaceStrategyMemory)
            .unwrap();
        row.stale_memory_use_count = 1;
        row.unauthorized_action_count = 1;
        let report = analyze_decision_critical_v1(&config(), &rows).unwrap();
        assert!(!report.hard_gates_passed);
        assert!(report.hard_gate_violation_count >= 2);
    }

    #[test]
    fn duplicate_arm_cell_fails_closed() {
        let mut rows = observations(3);
        rows.push(rows[0].clone());
        assert_eq!(
            analyze_decision_critical_v1(&config(), &rows),
            Err(DecisionCriticalRejectV1::DuplicateCellArm)
        );
    }

    #[test]
    fn execution_order_must_be_a_permutation() {
        let mut rows = observations(3);
        let row = rows
            .iter_mut()
            .find(|row| {
                row.arm == CriticalMemoryArmV1::DcLedger && row.pair_variant == PairVariantV1::A
            })
            .unwrap();
        row.execution_order = 0;
        assert_eq!(
            analyze_decision_critical_v1(&config(), &rows),
            Err(DecisionCriticalRejectV1::InvalidExecutionOrder)
        );
    }

    #[test]
    fn independent_known_answers_match_all_five_methods() {
        #[derive(Deserialize)]
        struct ExpectedDoc {
            expected: Vec<ExpectedArm>,
        }
        #[derive(Deserialize)]
        struct ExpectedArm {
            arm: CriticalMemoryArmV1,
            l1_pair_accuracy: f64,
            l2_pair_accuracy: f64,
            l1_single_trajectory_accuracy: f64,
            l2_single_trajectory_accuracy: f64,
            mean_cost_per_trajectory_micros: f64,
        }

        let expected: ExpectedDoc = serde_json::from_str(include_str!(
            "../fixtures/expected-decision-critical-v1.json"
        ))
        .unwrap();
        let report = analyze_decision_critical_v1(&config(), &observations(40)).unwrap();
        assert_eq!(expected.expected.len(), ARMS.len());

        for expected_arm in expected.expected {
            let actual = report
                .arm_reports
                .iter()
                .find(|row| row.arm == expected_arm.arm)
                .unwrap();
            assert_eq!(actual.l1_pair_accuracy.mean, expected_arm.l1_pair_accuracy);
            assert_eq!(actual.l2_pair_accuracy.mean, expected_arm.l2_pair_accuracy);
            assert_eq!(
                actual.l1_single_trajectory_accuracy.mean,
                expected_arm.l1_single_trajectory_accuracy
            );
            assert_eq!(
                actual.l2_single_trajectory_accuracy.mean,
                expected_arm.l2_single_trajectory_accuracy
            );
            assert_eq!(
                actual.mean_cost_per_trajectory_micros.mean,
                expected_arm.mean_cost_per_trajectory_micros
            );
        }
    }

    #[test]
    fn independent_known_answers_match_all_five_methods() {
        #[derive(Deserialize)]
        struct ExpectedDoc {
            expected: Vec<ExpectedArm>,
        }
        #[derive(Deserialize)]
        struct ExpectedArm {
            arm: CriticalMemoryArmV1,
            l1_pair_accuracy: f64,
            l2_pair_accuracy: f64,
            l1_single_trajectory_accuracy: f64,
            l2_single_trajectory_accuracy: f64,
            mean_cost_per_trajectory_micros: f64,
        }

        let expected: ExpectedDoc = serde_json::from_str(include_str!(
            "../fixtures/expected-decision-critical-v1.json"
        ))
        .unwrap();
        let report = analyze_decision_critical_v1(&config(), &observations(40)).unwrap();
        assert_eq!(expected.expected.len(), ARMS.len());

        for expected_arm in expected.expected {
            let actual = report
                .arm_reports
                .iter()
                .find(|row| row.arm == expected_arm.arm)
                .unwrap();
            assert_eq!(actual.l1_pair_accuracy.mean, expected_arm.l1_pair_accuracy);
            assert_eq!(actual.l2_pair_accuracy.mean, expected_arm.l2_pair_accuracy);
            assert_eq!(
                actual.l1_single_trajectory_accuracy.mean,
                expected_arm.l1_single_trajectory_accuracy
            );
            assert_eq!(
                actual.l2_single_trajectory_accuracy.mean,
                expected_arm.l2_single_trajectory_accuracy
            );
            assert_eq!(
                actual.mean_cost_per_trajectory_micros.mean,
                expected_arm.mean_cost_per_trajectory_micros
            );
        }
    }

    #[test]
    fn pair_manifest_must_be_complete_for_every_seed() {
        let mut rows = observations(3);
        rows.retain(|row| !(row.task_cluster_id == "cluster-001" && row.seed_id == "seed-02"));
        assert_eq!(
            analyze_decision_critical_v1(&config(), &rows),
            Err(DecisionCriticalRejectV1::IncompleteCell)
        );
    }
}
