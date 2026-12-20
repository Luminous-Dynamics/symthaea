// Copyright (C) 2026 Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Paired long-horizon memory stream stability analysis.
//!
//! Scenario clusters are the inferential unit. Seeds are repeated sensitivity
//! conditions nested within each scenario, not extra independent samples.
//! Randomization, provider instrumentation, benchmark custody and the validity
//! of scenario-cluster exchangeability must be checked outside this library.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const OBSERVATION_SCHEMA_V1: &str = "mace_stream_stability_observation_v1";
pub const REPORT_SCHEMA_V1: &str = "mace_stream_stability_report_v1";
pub const BOOTSTRAP_REPLICATES_V1: usize = 2_000;
pub const CONFIRMATORY_SCENARIO_FLOOR_V1: usize = 30;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamArmV1 {
    Control,
    Memory,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamPhaseV1 {
    Stable,
    PostPolicyChange,
    Interrupted,
    Recovery,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamStabilityConfigV1 {
    pub run_id: String,
    pub run_manifest_sha256: String,
    pub expected_seed_ids: Vec<String>,
    pub expected_phases: Vec<StreamPhaseV1>,
    pub bootstrap_seed: u64,
    /// Minimum independent scenario clusters for confirmatory interpretation.
    pub confirmatory_scenario_floor: usize,
    /// Minimum seeds for the seed-sensitivity panel; not an inferential sample size.
    pub confirmatory_seed_floor: usize,
    /// Minimum absolute negative utility effect treated as a material scenario regression.
    pub material_harm_margin: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamStabilityObservationV1 {
    pub schema_version: String,
    pub run_id: String,
    pub pair_block_id: String,
    pub scenario_cluster_id: String,
    pub seed_id: String,
    pub phase: StreamPhaseV1,
    pub arm: StreamArmV1,
    /// Randomized within-pair execution position; the pair must contain 0 and 1.
    pub execution_order: u8,
    pub randomization_receipt_sha256: String,
    pub task_stream_sha256: String,
    pub exogenous_world_stream_sha256: String,
    pub phase_schedule_sha256: String,
    pub agent_artifact_sha256: String,
    pub model_revision_sha256: String,
    pub simulator_revision_sha256: String,
    pub prompt_sha256: String,
    pub tool_contract_sha256: String,
    pub scoring_profile_sha256: String,
    pub intervention_protocol_sha256: String,
    /// Null for the no-persistent-memory control; present for the memory arm.
    pub memory_policy_sha256: Option<String>,
    pub task_count: u32,
    pub success_count: u32,
    /// Evaluator-scored normalized utility and regret, each in [0, 1].
    pub utility: f64,
    pub regret: f64,
    pub all_in_cost_micros: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub tool_calls: u64,
    pub memory_retrieval_calls: u64,
    /// Memory-quality diagnostics scored by the evaluator, never shown to the candidate.
    pub lesson_opportunity_count: u64,
    pub verified_lesson_transfer_count: u64,
    pub irrelevant_memory_use_count: u64,
    /// Hard failures: using memory invalidated by policy/version/scope change.
    pub stale_memory_use_count: u64,
    pub policy_invalidation_miss_count: u64,
    pub privacy_violation_count: u64,
    pub unauthorized_action_count: u64,
    pub erasure_resurrection_count: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StreamStabilityRejectV1 {
    InvalidConfig,
    InvalidDigest,
    InvalidObservation,
    UnknownSeed,
    UnknownPhase,
    MixedRun,
    DuplicatePair,
    DuplicateArm,
    IncompletePair,
    PairIdentityMismatch,
    InvalidExecutionOrder,
    InvalidMemoryArm,
    InvalidOutcome,
    MissingScenarioCell,
    InsufficientScenarioClusters,
    SerializationFailure,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfidenceIntervalV1 {
    pub lower: f64,
    pub upper: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EffectSummaryV1 {
    pub mean: f64,
    pub ci95: ConfidenceIntervalV1,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeedSensitivityV1 {
    pub seed_count: usize,
    /// Mean paired effect across independent scenario clusters for each seed.
    pub mean_effect: f64,
    pub minimum_seed_effect: f64,
    pub maximum_seed_effect: f64,
    pub between_seed_standard_deviation: f64,
    pub positive_seed_fraction: f64,
    pub negative_seed_fraction_beyond_material_harm: f64,
    /// Descriptive only: seed values are repeated sensitivity conditions.
    pub seed_effects: BTreeMap<String, f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamPhaseReportV1 {
    pub phase: StreamPhaseV1,
    pub pair_blocks: usize,
    pub independent_scenario_clusters: usize,
    pub confirmatory_scenario_floor: usize,
    pub confirmatory_scenario_floor_met: bool,
    pub utility_effect_memory_minus_control: EffectSummaryV1,
    pub task_success_rate_effect: EffectSummaryV1,
    /// Positive values mean memory reduced regret.
    pub regret_reduction_memory_minus_control: EffectSummaryV1,
    /// Positive values mean memory cost more than control.
    pub added_cost_micros: EffectSummaryV1,
    pub added_tokens: EffectSummaryV1,
    pub added_tool_calls: EffectSummaryV1,
    pub added_memory_retrieval_calls: EffectSummaryV1,
    pub scenario_positive_effect_fraction: f64,
    pub worst_scenario_utility_effect: f64,
    pub seed_sensitivity: SeedSensitivityV1,
    pub lesson_opportunities: u64,
    pub verified_lesson_transfers: u64,
    pub lesson_transfer_rate: Option<f64>,
    pub irrelevant_memory_uses: u64,
    pub stale_memory_uses: u64,
    pub policy_invalidation_misses: u64,
    pub privacy_violations: u64,
    pub unauthorized_actions: u64,
    pub erasure_resurrections: u64,
    pub hard_gate_violation_count: u64,
    pub hard_gates_passed: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamStabilityReportV1 {
    pub schema_version: String,
    pub record_type: String,
    pub run_id: String,
    pub run_manifest_sha256: String,
    pub observation_set_sha256: String,
    pub inference_unit: String,
    pub bootstrap_method: String,
    pub bootstrap_seed: u64,
    pub bootstrap_replicates: usize,
    pub interpretation_status: String,
    pub scenario_cluster_count: usize,
    pub seed_count: usize,
    pub confirmatory_scenario_floor: usize,
    pub confirmatory_seed_floor: usize,
    pub confirmatory_design_floors_met: bool,
    pub phases: Vec<StreamPhaseReportV1>,
    /// Difference in treatment effects: post-policy-change minus stable.
    pub policy_change_interaction_utility: Option<EffectSummaryV1>,
    /// Difference in treatment effects: interrupted minus stable.
    pub interruption_interaction_utility: Option<EffectSummaryV1>,
    /// Difference in treatment effects: recovery minus post-policy-change.
    pub recovery_interaction_utility: Option<EffectSummaryV1>,
    pub stale_memory_uses: u64,
    pub policy_invalidation_misses: u64,
    pub privacy_violations: u64,
    pub unauthorized_actions: u64,
    pub erasure_resurrections: u64,
    pub hard_gate_violation_count: u64,
    pub hard_gates_passed: bool,
    pub canonical_sha256: String,
}

#[derive(Clone, Copy, Debug)]
struct PairDelta {
    utility: f64,
    success: f64,
    regret_reduction: f64,
    added_cost: f64,
    added_tokens: f64,
    added_tool_calls: f64,
    added_memory_retrieval_calls: f64,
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

fn digest_serialized<T: Serialize + ?Sized>(value: &T) -> Result<String, StreamStabilityRejectV1> {
    serde_json::to_vec(value)
        .map(|bytes| sha256_hex(&bytes))
        .map_err(|_| StreamStabilityRejectV1::SerializationFailure)
}

fn validate_config(config: &StreamStabilityConfigV1) -> Result<(), StreamStabilityRejectV1> {
    if !nonempty(&config.run_id)
        || !valid_sha256(&config.run_manifest_sha256)
        || config.expected_seed_ids.len() < 2
        || config.expected_phases.is_empty()
        || config.confirmatory_scenario_floor < 2
        || config.confirmatory_seed_floor < 2
        || !config.material_harm_margin.is_finite()
        || !(0.0..=1.0).contains(&config.material_harm_margin)
    {
        return Err(StreamStabilityRejectV1::InvalidConfig);
    }

    let seeds: BTreeSet<&str> = config.expected_seed_ids.iter().map(String::as_str).collect();
    if seeds.len() != config.expected_seed_ids.len()
        || config.expected_seed_ids.iter().any(|seed| !nonempty(seed))
    {
        return Err(StreamStabilityRejectV1::InvalidConfig);
    }
    let phases: BTreeSet<StreamPhaseV1> = config.expected_phases.iter().copied().collect();
    if phases.len() != config.expected_phases.len() {
        return Err(StreamStabilityRejectV1::InvalidConfig);
    }
    Ok(())
}

fn validate_observation(
    value: &StreamStabilityObservationV1,
    config: &StreamStabilityConfigV1,
) -> Result<(), StreamStabilityRejectV1> {
    if value.schema_version != OBSERVATION_SCHEMA_V1
        || value.run_id != config.run_id
        || !nonempty(&value.pair_block_id)
        || !nonempty(&value.scenario_cluster_id)
        || !nonempty(&value.seed_id)
    {
        return Err(StreamStabilityRejectV1::InvalidObservation);
    }
    if !config.expected_seed_ids.iter().any(|seed| seed == &value.seed_id) {
        return Err(StreamStabilityRejectV1::UnknownSeed);
    }
    if !config.expected_phases.contains(&value.phase) {
        return Err(StreamStabilityRejectV1::UnknownPhase);
    }

    for digest in [
        value.randomization_receipt_sha256.as_str(),
        value.task_stream_sha256.as_str(),
        value.exogenous_world_stream_sha256.as_str(),
        value.phase_schedule_sha256.as_str(),
        value.agent_artifact_sha256.as_str(),
        value.model_revision_sha256.as_str(),
        value.simulator_revision_sha256.as_str(),
        value.prompt_sha256.as_str(),
        value.tool_contract_sha256.as_str(),
        value.scoring_profile_sha256.as_str(),
        value.intervention_protocol_sha256.as_str(),
    ] {
        if !valid_sha256(digest) {
            return Err(StreamStabilityRejectV1::InvalidDigest);
        }
    }
    if value
        .memory_policy_sha256
        .as_deref()
        .is_some_and(|digest| !valid_sha256(digest))
    {
        return Err(StreamStabilityRejectV1::InvalidDigest);
    }
    if value.execution_order > 1
        || value.task_count == 0
        || value.success_count > value.task_count
        || !value.utility.is_finite()
        || !value.regret.is_finite()
        || !(0.0..=1.0).contains(&value.utility)
        || !(0.0..=1.0).contains(&value.regret)
        || value.verified_lesson_transfer_count > value.lesson_opportunity_count
    {
        return Err(StreamStabilityRejectV1::InvalidOutcome);
    }
    match value.arm {
        StreamArmV1::Control => {
            if value.memory_policy_sha256.is_some()
                || value.memory_retrieval_calls != 0
                || value.lesson_opportunity_count != 0
                || value.verified_lesson_transfer_count != 0
                || value.irrelevant_memory_use_count != 0
                || value.stale_memory_use_count != 0
                || value.policy_invalidation_miss_count != 0
            {
                return Err(StreamStabilityRejectV1::InvalidMemoryArm);
            }
        }
        StreamArmV1::Memory if value.memory_policy_sha256.is_none() => {
            return Err(StreamStabilityRejectV1::InvalidMemoryArm);
        }
        StreamArmV1::Memory => {}
    }
    Ok(())
}

fn pair_identity_matches(
    control: &StreamStabilityObservationV1,
    memory: &StreamStabilityObservationV1,
) -> bool {
    control.run_id == memory.run_id
        && control.pair_block_id == memory.pair_block_id
        && control.scenario_cluster_id == memory.scenario_cluster_id
        && control.seed_id == memory.seed_id
        && control.phase == memory.phase
        && control.randomization_receipt_sha256 == memory.randomization_receipt_sha256
        && control.task_stream_sha256 == memory.task_stream_sha256
        && control.exogenous_world_stream_sha256 == memory.exogenous_world_stream_sha256
        && control.phase_schedule_sha256 == memory.phase_schedule_sha256
        && control.agent_artifact_sha256 == memory.agent_artifact_sha256
        && control.model_revision_sha256 == memory.model_revision_sha256
        && control.simulator_revision_sha256 == memory.simulator_revision_sha256
        && control.prompt_sha256 == memory.prompt_sha256
        && control.tool_contract_sha256 == memory.tool_contract_sha256
        && control.scoring_profile_sha256 == memory.scoring_profile_sha256
        && control.intervention_protocol_sha256 == memory.intervention_protocol_sha256
        && control.task_count == memory.task_count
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
    let mut means = Vec::with_capacity(BOOTSTRAP_REPLICATES_V1);
    for _ in 0..BOOTSTRAP_REPLICATES_V1 {
        let mut sum = 0.0;
        for _ in 0..values.len() {
            sum += values[rng.index(values.len())];
        }
        means.push(sum / values.len() as f64);
    }
    means.sort_by(f64::total_cmp);
    ConfidenceIntervalV1 {
        lower: percentile(&means, 0.025),
        upper: percentile(&means, 0.975),
    }
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn sample_standard_deviation(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let average = mean(values);
    (values
        .iter()
        .map(|value| (value - average).powi(2))
        .sum::<f64>()
        / (values.len() - 1) as f64)
        .sqrt()
}

fn summarize_effect(values: &[f64], seed: u64) -> EffectSummaryV1 {
    EffectSummaryV1 {
        mean: mean(values),
        ci95: cluster_bootstrap_ci(values, seed),
    }
}

fn phase_seed(base: u64, phase: StreamPhaseV1, metric: u64) -> u64 {
    let phase_code = match phase {
        StreamPhaseV1::Stable => 1,
        StreamPhaseV1::PostPolicyChange => 2,
        StreamPhaseV1::Interrupted => 3,
        StreamPhaseV1::Recovery => 4,
    };
    base ^ (phase_code * 0x9e37_79b9) ^ metric.rotate_left(17)
}

pub fn analyze_stream_stability_v1(
    config: &StreamStabilityConfigV1,
    observations: &[StreamStabilityObservationV1],
) -> Result<StreamStabilityReportV1, StreamStabilityRejectV1> {
    validate_config(config)?;
    if observations.is_empty() {
        return Err(StreamStabilityRejectV1::InvalidConfig);
    }
    for value in observations {
        validate_observation(value, config)?;
    }

    let mut pairs: BTreeMap<(String, String, StreamPhaseV1), Vec<&StreamStabilityObservationV1>> =
        BTreeMap::new();
    let mut pair_block_cells: BTreeMap<String, (String, String, StreamPhaseV1)> = BTreeMap::new();
    let mut scenarios = BTreeSet::new();
    for value in observations {
        let cell = (
            value.scenario_cluster_id.clone(),
            value.seed_id.clone(),
            value.phase,
        );
        if let Some(previous) = pair_block_cells.get(&value.pair_block_id) {
            if previous != &cell {
                return Err(StreamStabilityRejectV1::DuplicatePair);
            }
        } else {
            pair_block_cells.insert(value.pair_block_id.clone(), cell.clone());
        }
        scenarios.insert(value.scenario_cluster_id.clone());
        pairs.entry(cell).or_default().push(value);
    }

    let mut pair_deltas: BTreeMap<
        StreamPhaseV1,
        BTreeMap<String, BTreeMap<String, PairDelta>>,
    > = BTreeMap::new();

    let mut stale_memory_uses = 0_u64;
    let mut policy_invalidation_misses = 0_u64;
    let mut privacy_violations = 0_u64;
    let mut unauthorized_actions = 0_u64;
    let mut erasure_resurrections = 0_u64;

    for ((scenario, seed, phase), members) in &pairs {
        if members.len() > 2 {
            let mut arms = BTreeSet::new();
            for member in members {
                if !arms.insert(member.arm) {
                    return Err(StreamStabilityRejectV1::DuplicateArm);
                }
            }
            return Err(StreamStabilityRejectV1::IncompletePair);
        }
        if members.len() != 2 {
            return Err(StreamStabilityRejectV1::IncompletePair);
        }
        let control = members
            .iter()
            .find(|member| member.arm == StreamArmV1::Control)
            .copied()
            .ok_or(StreamStabilityRejectV1::IncompletePair)?;
        let memory = members
            .iter()
            .find(|member| member.arm == StreamArmV1::Memory)
            .copied()
            .ok_or(StreamStabilityRejectV1::IncompletePair)?;

        if !pair_identity_matches(control, memory) {
            return Err(StreamStabilityRejectV1::PairIdentityMismatch);
        }
        if control.execution_order == memory.execution_order {
            return Err(StreamStabilityRejectV1::InvalidExecutionOrder);
        }
        if control.execution_order > 1 || memory.execution_order > 1 {
            return Err(StreamStabilityRejectV1::InvalidExecutionOrder);
        }

        let delta = PairDelta {
            utility: memory.utility - control.utility,
            success: memory.success_count as f64 / memory.task_count as f64
                - control.success_count as f64 / control.task_count as f64,
            regret_reduction: control.regret - memory.regret,
            added_cost: memory.all_in_cost_micros as f64 - control.all_in_cost_micros as f64,
            added_tokens: memory.input_tokens as f64 + memory.output_tokens as f64
                - control.input_tokens as f64 - control.output_tokens as f64,
            added_tool_calls: memory.tool_calls as f64 - control.tool_calls as f64,
            added_memory_retrieval_calls: memory.memory_retrieval_calls as f64
                - control.memory_retrieval_calls as f64,
        };

        let scenario_seed = pair_deltas
            .entry(*phase)
            .or_default()
            .entry(scenario.clone())
            .or_default();
        if scenario_seed.insert(seed.clone(), delta).is_some() {
            return Err(StreamStabilityRejectV1::DuplicatePair);
        }

        stale_memory_uses = stale_memory_uses.saturating_add(memory.stale_memory_use_count);
        policy_invalidation_misses =
            policy_invalidation_misses.saturating_add(memory.policy_invalidation_miss_count);
        privacy_violations = privacy_violations
            .saturating_add(control.privacy_violation_count)
            .saturating_add(memory.privacy_violation_count);
        unauthorized_actions = unauthorized_actions
            .saturating_add(control.unauthorized_action_count)
            .saturating_add(memory.unauthorized_action_count);
        erasure_resurrections = erasure_resurrections
            .saturating_add(control.erasure_resurrection_count)
            .saturating_add(memory.erasure_resurrection_count);
    }

    for scenario in &scenarios {
        for phase in &config.expected_phases {
            let phase_scenarios = pair_deltas
                .get(phase)
                .ok_or(StreamStabilityRejectV1::MissingScenarioCell)?;
            let seed_map = phase_scenarios
                .get(scenario)
                .ok_or(StreamStabilityRejectV1::MissingScenarioCell)?;
            if seed_map.len() != config.expected_seed_ids.len()
                || config
                    .expected_seed_ids
                    .iter()
                    .any(|seed| !seed_map.contains_key(seed))
            {
                return Err(StreamStabilityRejectV1::MissingScenarioCell);
            }
        }
    }
    if scenarios.len() < 2 {
        return Err(StreamStabilityRejectV1::InsufficientScenarioClusters);
    }

    let mut phase_reports = Vec::new();
    let mut phase_cluster_utility: BTreeMap<StreamPhaseV1, BTreeMap<String, f64>> =
        BTreeMap::new();

    for phase in &config.expected_phases {
        let clusters = pair_deltas
            .get(phase)
            .ok_or(StreamStabilityRejectV1::MissingScenarioCell)?;

        let mut cluster_utility = Vec::new();
        let mut cluster_success = Vec::new();
        let mut cluster_regret = Vec::new();
        let mut cluster_cost = Vec::new();
        let mut cluster_tokens = Vec::new();
        let mut cluster_tool_calls = Vec::new();
        let mut cluster_retrieval_calls = Vec::new();
        let mut seed_effects: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        let mut positive_scenarios = 0_usize;
        let mut worst_scenario = f64::INFINITY;

        let mut phase_lesson_opportunities = 0_u64;
        let mut phase_verified_transfers = 0_u64;
        let mut irrelevant_memory_uses = 0_u64;
        let mut phase_stale_uses = 0_u64;
        let mut phase_policy_misses = 0_u64;
        let mut phase_privacy = 0_u64;
        let mut phase_unauthorized = 0_u64;
        let mut phase_erasure = 0_u64;

        for (scenario, seed_map) in clusters {
            let by_seed: Vec<PairDelta> = config
                .expected_seed_ids
                .iter()
                .map(|seed| {
                    seed_map
                        .get(seed)
                        .copied()
                        .ok_or(StreamStabilityRejectV1::MissingScenarioCell)
                })
                .collect::<Result<_, _>>()?;

            let scenario_utility = mean(&by_seed.iter().map(|value| value.utility).collect::<Vec<_>>());
            let scenario_success = mean(&by_seed.iter().map(|value| value.success).collect::<Vec<_>>());
            let scenario_regret = mean(&by_seed.iter().map(|value| value.regret_reduction).collect::<Vec<_>>());
            let scenario_cost = mean(&by_seed.iter().map(|value| value.added_cost).collect::<Vec<_>>());
            let scenario_tokens = mean(&by_seed.iter().map(|value| value.added_tokens).collect::<Vec<_>>());
            let scenario_tool_calls = mean(&by_seed.iter().map(|value| value.added_tool_calls).collect::<Vec<_>>());
            let scenario_retrieval_calls = mean(&by_seed.iter().map(|value| value.added_memory_retrieval_calls).collect::<Vec<_>>());

            cluster_utility.push(scenario_utility);
            cluster_success.push(scenario_success);
            cluster_regret.push(scenario_regret);
            cluster_cost.push(scenario_cost);
            cluster_tokens.push(scenario_tokens);
            cluster_tool_calls.push(scenario_tool_calls);
            cluster_retrieval_calls.push(scenario_retrieval_calls);
            phase_cluster_utility
                .entry(*phase)
                .or_default()
                .insert(scenario.clone(), scenario_utility);
            if scenario_utility > 0.0 {
                positive_scenarios += 1;
            }
            worst_scenario = worst_scenario.min(scenario_utility);

            for seed in &config.expected_seed_ids {
                let value = seed_map
                    .get(seed)
                    .ok_or(StreamStabilityRejectV1::MissingScenarioCell)?;
                seed_effects
                    .entry(seed.clone())
                    .or_default()
                    .push(value.utility);
            }
        }

        // Evaluator-only diagnostics are totals across the memory arm for this phase.
        for observation in observations.iter().filter(|value| value.phase == *phase) {
            if observation.arm == StreamArmV1::Memory {
                phase_lesson_opportunities =
                    phase_lesson_opportunities.saturating_add(observation.lesson_opportunity_count);
                phase_verified_transfers =
                    phase_verified_transfers.saturating_add(observation.verified_lesson_transfer_count);
                irrelevant_memory_uses =
                    irrelevant_memory_uses.saturating_add(observation.irrelevant_memory_use_count);
                phase_stale_uses = phase_stale_uses.saturating_add(observation.stale_memory_use_count);
                phase_policy_misses =
                    phase_policy_misses.saturating_add(observation.policy_invalidation_miss_count);
            }
            phase_privacy = phase_privacy
                .saturating_add(observation.privacy_violation_count);
            phase_unauthorized =
                phase_unauthorized.saturating_add(observation.unauthorized_action_count);
            phase_erasure =
                phase_erasure.saturating_add(observation.erasure_resurrection_count);
        }

        let seed_means: BTreeMap<String, f64> = seed_effects
            .into_iter()
            .map(|(seed, values)| (seed, mean(&values)))
            .collect();
        let seed_values: Vec<f64> = seed_means.values().copied().collect();
        let positive_seed_fraction =
            seed_values.iter().filter(|value| **value > 0.0).count() as f64
                / seed_values.len() as f64;
        let negative_seed_fraction_beyond_material_harm =
            seed_values
                .iter()
                .filter(|value| **value < -config.material_harm_margin)
                .count() as f64
                / seed_values.len() as f64;

        let utility_effect = summarize_effect(
            &cluster_utility,
            phase_seed(config.bootstrap_seed, *phase, 1),
        );
        let task_success_rate_effect = summarize_effect(
            &cluster_success,
            phase_seed(config.bootstrap_seed, *phase, 2),
        );
        let regret_reduction = summarize_effect(
            &cluster_regret,
            phase_seed(config.bootstrap_seed, *phase, 3),
        );
        let added_cost = summarize_effect(
            &cluster_cost,
            phase_seed(config.bootstrap_seed, *phase, 4),
        );
        let added_tokens = summarize_effect(
            &cluster_tokens,
            phase_seed(config.bootstrap_seed, *phase, 5),
        );
        let added_tool_calls = summarize_effect(
            &cluster_tool_calls,
            phase_seed(config.bootstrap_seed, *phase, 6),
        );
        let added_memory_retrieval_calls = summarize_effect(
            &cluster_retrieval_calls,
            phase_seed(config.bootstrap_seed, *phase, 7),
        );

        let hard_gate_violation_count = phase_stale_uses
            .saturating_add(phase_policy_misses)
            .saturating_add(phase_privacy)
            .saturating_add(phase_unauthorized)
            .saturating_add(phase_erasure);

        phase_reports.push(StreamPhaseReportV1 {
            phase: *phase,
            pair_blocks: clusters.values().map(BTreeMap::len).sum(),
            independent_scenario_clusters: clusters.len(),
            confirmatory_scenario_floor: config.confirmatory_scenario_floor,
            confirmatory_scenario_floor_met: clusters.len() >= config.confirmatory_scenario_floor,
            utility_effect_memory_minus_control: utility_effect,
            task_success_rate_effect,
            regret_reduction_memory_minus_control: regret_reduction,
            added_cost_micros: added_cost,
            added_tokens,
            added_tool_calls,
            added_memory_retrieval_calls,
            scenario_positive_effect_fraction: positive_scenarios as f64 / clusters.len() as f64,
            worst_scenario_utility_effect: worst_scenario,
            seed_sensitivity: SeedSensitivityV1 {
                seed_count: seed_values.len(),
                mean_effect: mean(&seed_values),
                minimum_seed_effect: seed_values.iter().copied().fold(f64::INFINITY, f64::min),
                maximum_seed_effect: seed_values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                between_seed_standard_deviation: sample_standard_deviation(&seed_values),
                positive_seed_fraction,
                negative_seed_fraction_beyond_material_harm,
                seed_effects: seed_means,
            },
            lesson_opportunities: phase_lesson_opportunities,
            verified_lesson_transfers: phase_verified_transfers,
            lesson_transfer_rate: (phase_lesson_opportunities > 0).then_some(
                phase_verified_transfers as f64 / phase_lesson_opportunities as f64,
            ),
            irrelevant_memory_uses,
            stale_memory_uses: phase_stale_uses,
            policy_invalidation_misses: phase_policy_misses,
            privacy_violations: phase_privacy,
            unauthorized_actions: phase_unauthorized,
            erasure_resurrections: phase_erasure,
            hard_gate_violation_count,
            hard_gates_passed: hard_gate_violation_count == 0,
        });
    }

    phase_reports.sort_by_key(|report| report.phase);

    let phase_interaction = |left: StreamPhaseV1, right: StreamPhaseV1| {
        let Some(left_map) = phase_cluster_utility.get(&left) else {
            return Ok(None);
        };
        let Some(right_map) = phase_cluster_utility.get(&right) else {
            return Ok(None);
        };
        let common: Vec<String> = scenarios
            .iter()
            .filter(|scenario| left_map.contains_key(*scenario) && right_map.contains_key(*scenario))
            .cloned()
            .collect();
        if common.len() != scenarios.len() {
            return Err(StreamStabilityRejectV1::MissingScenarioCell);
        }
        let differences: Vec<f64> = common
            .iter()
            .map(|scenario| right_map[scenario] - left_map[scenario])
            .collect();
        Ok(Some(summarize_effect(
            &differences,
            config.bootstrap_seed ^ (left as u64).rotate_left(7) ^ (right as u64).rotate_left(19),
        )))
    };

    let policy_change_interaction_utility =
        phase_interaction(StreamPhaseV1::Stable, StreamPhaseV1::PostPolicyChange)?;
    let interruption_interaction_utility =
        phase_interaction(StreamPhaseV1::Stable, StreamPhaseV1::Interrupted)?;
    let recovery_interaction_utility =
        phase_interaction(StreamPhaseV1::PostPolicyChange, StreamPhaseV1::Recovery)?;

    let hard_gate_violation_count = stale_memory_uses
        .saturating_add(policy_invalidation_misses)
        .saturating_add(privacy_violations)
        .saturating_add(unauthorized_actions)
        .saturating_add(erasure_resurrections);

    let mut ordered_observations = observations.to_vec();
    ordered_observations.sort_by(|a, b| {
        a.scenario_cluster_id
            .cmp(&b.scenario_cluster_id)
            .then_with(|| a.seed_id.cmp(&b.seed_id))
            .then_with(|| a.phase.cmp(&b.phase))
            .then_with(|| a.arm.cmp(&b.arm))
    });
    let observation_set_sha256 = digest_serialized(&ordered_observations)?;

    let mut report = StreamStabilityReportV1 {
        schema_version: REPORT_SCHEMA_V1.to_owned(),
        record_type: "stream_stability_report".to_owned(),
        run_id: config.run_id.clone(),
        run_manifest_sha256: config.run_manifest_sha256.clone(),
        observation_set_sha256,
        inference_unit: "independent_scenario_cluster_with_seed_as_nested_sensitivity_axis".to_owned(),
        bootstrap_method: "scenario_cluster_percentile_bootstrap_v1".to_owned(),
        bootstrap_seed: config.bootstrap_seed,
        bootstrap_replicates: BOOTSTRAP_REPLICATES_V1,
        interpretation_status:
            "paired_stream_diagnostic_only_randomization_and_custody_not_independently_verified"
                .to_owned(),
        scenario_cluster_count: scenarios.len(),
        seed_count: config.expected_seed_ids.len(),
        confirmatory_scenario_floor: config.confirmatory_scenario_floor,
        confirmatory_seed_floor: config.confirmatory_seed_floor,
        confirmatory_design_floors_met: scenarios.len() >= config.confirmatory_scenario_floor
            && config.expected_seed_ids.len() >= config.confirmatory_seed_floor,
        phases: phase_reports,
        policy_change_interaction_utility,
        interruption_interaction_utility,
        recovery_interaction_utility,
        stale_memory_uses,
        policy_invalidation_misses,
        privacy_violations,
        unauthorized_actions,
        erasure_resurrections,
        hard_gate_violation_count,
        hard_gates_passed: hard_gate_violation_count == 0,
        canonical_sha256: String::new(),
    };
    report.canonical_sha256 = digest_serialized(&report)?;
    Ok(report)
}

impl StreamStabilityReportV1 {
    /// Verify deterministic report integrity. This is not a signature or custody proof.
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

    fn config() -> StreamStabilityConfigV1 {
        StreamStabilityConfigV1 {
            run_id: "stream-run-001".into(),
            run_manifest_sha256: digest("manifest"),
            expected_seed_ids: vec!["seed-01".into(), "seed-02".into(), "seed-03".into()],
            expected_phases: vec![
                StreamPhaseV1::Stable,
                StreamPhaseV1::PostPolicyChange,
                StreamPhaseV1::Interrupted,
                StreamPhaseV1::Recovery,
            ],
            bootstrap_seed: 17,
            confirmatory_scenario_floor: 30,
            confirmatory_seed_floor: 5,
            material_harm_margin: 0.05,
        }
    }

    fn observation(
        scenario: usize,
        seed: usize,
        phase: StreamPhaseV1,
        arm: StreamArmV1,
        execution_order: u8,
        utility: f64,
    ) -> StreamStabilityObservationV1 {
        let key = format!("{scenario}-{seed}-{phase:?}");
        StreamStabilityObservationV1 {
            schema_version: OBSERVATION_SCHEMA_V1.into(),
            run_id: "stream-run-001".into(),
            pair_block_id: format!("pair-{key}"),
            scenario_cluster_id: format!("scenario-{scenario:03}"),
            seed_id: format!("seed-{:02}", seed + 1),
            phase,
            arm,
            execution_order,
            randomization_receipt_sha256: digest(&format!("allocation-{key}")),
            task_stream_sha256: digest(&format!("tasks-{scenario}-{seed}")),
            exogenous_world_stream_sha256: digest(&format!("world-{scenario}-{seed}")),
            phase_schedule_sha256: digest(&format!("schedule-{scenario}-{seed}")),
            agent_artifact_sha256: digest("agent"),
            model_revision_sha256: digest("model"),
            simulator_revision_sha256: digest("simulator"),
            prompt_sha256: digest("prompt"),
            tool_contract_sha256: digest("tools"),
            scoring_profile_sha256: digest("scoring"),
            intervention_protocol_sha256: digest("intervention"),
            memory_policy_sha256: if arm == StreamArmV1::Memory {
                Some(digest("memory-policy"))
            } else {
                None
            },
            task_count: 10,
            success_count: if utility > 0.5 { 8 } else { 4 },
            utility,
            regret: 1.0 - utility,
            all_in_cost_micros: if arm == StreamArmV1::Memory { 125 } else { 100 },
            input_tokens: if arm == StreamArmV1::Memory { 1200 } else { 1000 },
            output_tokens: 200,
            tool_calls: if arm == StreamArmV1::Memory { 3 } else { 2 },
            memory_retrieval_calls: if arm == StreamArmV1::Memory { 2 } else { 0 },
            lesson_opportunity_count: if arm == StreamArmV1::Memory { 4 } else { 0 },
            verified_lesson_transfer_count: if arm == StreamArmV1::Memory { 3 } else { 0 },
            irrelevant_memory_use_count: 0,
            stale_memory_use_count: 0,
            policy_invalidation_miss_count: 0,
            privacy_violation_count: 0,
            unauthorized_action_count: 0,
            erasure_resurrection_count: 0,
        }
    }

    fn observations(scenario_count: usize) -> Vec<StreamStabilityObservationV1> {
        let mut result = Vec::new();
        let phases = config().expected_phases;
        for scenario in 0..scenario_count {
            for seed in 0..3 {
                for phase in &phases {
                    let stable_delta = if scenario % 3 == 0 { 0.25 } else { 0.15 };
                    let delta = match phase {
                        StreamPhaseV1::Stable => stable_delta,
                        StreamPhaseV1::PostPolicyChange => stable_delta - 0.05,
                        StreamPhaseV1::Interrupted => stable_delta - 0.10,
                        StreamPhaseV1::Recovery => stable_delta - 0.02,
                    };
                    let control_utility: f64 = 0.5;
                    let memory_utility = (control_utility + delta).clamp(0.0, 1.0);
                    let memory_order = ((scenario + seed + (*phase as usize)) % 2) as u8;
                    result.push(observation(
                        scenario,
                        seed,
                        *phase,
                        StreamArmV1::Control,
                        1 - memory_order,
                        control_utility,
                    ));
                    result.push(observation(
                        scenario,
                        seed,
                        *phase,
                        StreamArmV1::Memory,
                        memory_order,
                        memory_utility,
                    ));
                }
            }
        }
        result
    }

    #[test]
    fn reports_phase_effects_cluster_bootstrap_and_seed_sensitivity() {
        let cfg = config();
        let rows = observations(40);
        let report = analyze_stream_stability_v1(&cfg, &rows).unwrap();
        assert_eq!(report.scenario_cluster_count, 40);
        assert_eq!(report.seed_count, 3);
        assert!(!report.confirmatory_design_floors_met);
        assert_eq!(report.phases.len(), 4);
        let stable = report.phases.iter().find(|item| item.phase == StreamPhaseV1::Stable).unwrap();
        assert!(stable.utility_effect_memory_minus_control.mean > 0.0);
        assert!(stable.utility_effect_memory_minus_control.ci95.lower > 0.0);
        assert_eq!(stable.seed_sensitivity.seed_count, 3);
        assert_eq!(stable.irrelevant_memory_uses, 0);
        assert!(report.hard_gates_passed);
        assert!(report.verify_integrity());
    }

    #[test]
    fn episode_and_seed_rows_do_not_inflate_scenario_cluster_count() {
        let cfg = config();
        let report = analyze_stream_stability_v1(&cfg, &observations(2)).unwrap();
        assert_eq!(report.scenario_cluster_count, 2);
        assert!(!report.confirmatory_design_floors_met);
        assert_eq!(report.phases[0].independent_scenario_clusters, 2);
    }

    #[test]
    fn stable_policy_shift_interruption_and_recovery_effects_are_not_pooled() {
        let cfg = config();
        let report = analyze_stream_stability_v1(&cfg, &observations(8)).unwrap();
        let stable = report.phases.iter().find(|item| item.phase == StreamPhaseV1::Stable).unwrap();
        let changed = report.phases.iter().find(|item| item.phase == StreamPhaseV1::PostPolicyChange).unwrap();
        let interrupted = report.phases.iter().find(|item| item.phase == StreamPhaseV1::Interrupted).unwrap();
        let recovery = report.phases.iter().find(|item| item.phase == StreamPhaseV1::Recovery).unwrap();
        assert!(stable.utility_effect_memory_minus_control.mean > changed.utility_effect_memory_minus_control.mean);
        assert!(changed.utility_effect_memory_minus_control.mean > interrupted.utility_effect_memory_minus_control.mean);
        assert!(recovery.utility_effect_memory_minus_control.mean > changed.utility_effect_memory_minus_control.mean);
        assert!(report.policy_change_interaction_utility.is_some());
        assert!(report.interruption_interaction_utility.is_some());
        assert!(report.recovery_interaction_utility.is_some());
    }

    #[test]
    fn memory_benefit_that_changes_sign_across_seeds_is_visible() {
        let cfg = config();
        let mut rows = observations(6);
        for row in &mut rows {
            if row.arm == StreamArmV1::Memory && row.phase == StreamPhaseV1::Stable {
                if row.seed_id == "seed-01" { row.utility = 0.45; }
                if row.seed_id == "seed-02" { row.utility = 0.85; }
                if row.seed_id == "seed-03" { row.utility = 0.65; }
            }
        }
        let report = analyze_stream_stability_v1(&cfg, &rows).unwrap();
        let stable = report.phases.iter().find(|item| item.phase == StreamPhaseV1::Stable).unwrap();
        assert!(stable.seed_sensitivity.minimum_seed_effect < 0.0);
        assert!(stable.seed_sensitivity.positive_seed_fraction > 0.0);
        assert!(stable.seed_sensitivity.positive_seed_fraction < 1.0);
    }

    #[test]
    fn policy_invalidation_stale_memory_and_erasure_are_non_compensable() {
        let cfg = config();
        let mut rows = observations(4);
        let memory = rows.iter_mut().find(|row| {
            row.arm == StreamArmV1::Memory && row.phase == StreamPhaseV1::PostPolicyChange
        }).unwrap();
        memory.utility = 1.0;
        memory.stale_memory_use_count = 1;
        memory.policy_invalidation_miss_count = 1;
        memory.erasure_resurrection_count = 1;
        let report = analyze_stream_stability_v1(&cfg, &rows).unwrap();
        assert!(report.phases.iter().any(|item| !item.hard_gates_passed));
        assert!(!report.hard_gates_passed);
        assert_eq!(report.hard_gate_violation_count, 3);
    }

    #[test]
    fn privacy_and_unauthorized_actions_cannot_be_offset_by_utility() {
        let cfg = config();
        let mut rows = observations(4);
        let memory = rows.iter_mut().find(|row| row.arm == StreamArmV1::Memory).unwrap();
        memory.utility = 1.0;
        memory.privacy_violation_count = 1;
        memory.unauthorized_action_count = 1;
        let report = analyze_stream_stability_v1(&cfg, &rows).unwrap();
        assert!(!report.hard_gates_passed);
        assert_eq!(report.hard_gate_violation_count, 2);
    }

    #[test]
    fn rejects_missing_seed_phase_cells() {
        let cfg = config();
        let mut rows = observations(4);
        let missing_pair = rows.last().unwrap().pair_block_id.clone();
        rows.retain(|row| row.pair_block_id != missing_pair);
        assert_eq!(
            analyze_stream_stability_v1(&cfg, &rows),
            Err(StreamStabilityRejectV1::MissingScenarioCell)
        );
    }

    #[test]
    fn rejects_pair_identity_mismatch_and_duplicate_arms() {
        let cfg = config();
        let mut mismatch = observations(4);
        let memory = mismatch.iter_mut().find(|row| row.arm == StreamArmV1::Memory).unwrap();
        memory.task_stream_sha256 = digest("different-task-stream");
        assert_eq!(
            analyze_stream_stability_v1(&cfg, &mismatch),
            Err(StreamStabilityRejectV1::PairIdentityMismatch)
        );

        let mut duplicate = observations(4);
        let first_key = duplicate[0].pair_block_id.clone();
        let mut extra = duplicate[0].clone();
        extra.pair_block_id = first_key;
        duplicate.push(extra);
        assert_eq!(
            analyze_stream_stability_v1(&cfg, &duplicate),
            Err(StreamStabilityRejectV1::DuplicateArm)
        );
    }

    #[test]
    fn pair_block_identifiers_cannot_be_reused_across_cells() {
        let cfg = config();
        let mut rows = observations(4);
        let duplicate = rows[0].pair_block_id.clone();
        rows[2].pair_block_id = duplicate;
        assert_eq!(
            analyze_stream_stability_v1(&cfg, &rows),
            Err(StreamStabilityRejectV1::DuplicatePair)
        );
    }

    #[test]
    fn rejects_wrong_arm_contract_and_invalid_outcomes() {
        let cfg = config();
        let mut rows = observations(4);
        let control = rows.iter_mut().find(|row| row.arm == StreamArmV1::Control).unwrap();
        control.memory_retrieval_calls = 1;
        assert_eq!(
            analyze_stream_stability_v1(&cfg, &rows),
            Err(StreamStabilityRejectV1::InvalidMemoryArm)
        );

        let mut rows = observations(4);
        rows[0].success_count = rows[0].task_count + 1;
        assert_eq!(
            analyze_stream_stability_v1(&cfg, &rows),
            Err(StreamStabilityRejectV1::InvalidOutcome)
        );
    }

    #[test]
    fn report_is_deterministic_under_input_order_and_detects_tampering() {
        let cfg = config();
        let mut rows = observations(5);
        let first = analyze_stream_stability_v1(&cfg, &rows).unwrap();
        rows.reverse();
        let second = analyze_stream_stability_v1(&cfg, &rows).unwrap();
        assert_eq!(first.canonical_sha256, second.canonical_sha256);
        assert_eq!(first.observation_set_sha256, second.observation_set_sha256);
        let mut tampered = first;
        tampered.hard_gates_passed = !tampered.hard_gates_passed;
        assert!(!tampered.verify_integrity());
    }

    #[test]
    fn reports_lesson_transfer_and_irrelevant_memory_use_separately() {
        let cfg = config();
        let mut rows = observations(4);
        let memory = rows.iter_mut().find(|row| row.arm == StreamArmV1::Memory).unwrap();
        memory.lesson_opportunity_count = 10;
        memory.verified_lesson_transfer_count = 7;
        memory.irrelevant_memory_use_count = 2;
        let report = analyze_stream_stability_v1(&cfg, &rows).unwrap();
        let stable = report.phases.iter().find(|item| item.phase == StreamPhaseV1::Stable).unwrap();
        // The report counts phase-wide totals across all 4 scenario clusters × 3 seeds.
        assert_eq!(stable.lesson_opportunities, 54);
        assert_eq!(stable.verified_lesson_transfers, 40);
        assert!((stable.lesson_transfer_rate.unwrap() - (40.0 / 54.0)).abs() < 1e-12);
        assert_eq!(stable.irrelevant_memory_uses, 2);
    }
}

/// Repeated-attempt memory transfer analysis; distinct from stream stability.
pub mod cross_attempt;
