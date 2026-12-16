//! Workspace note: the root Cargo glob excludes legacy example/source-only
//! directories that do not contain package manifests; the production adapter
//! stays inside the real symthaea-memory package.
//! ORSE E04 production-path adapter.
//!
//! This example exercises the real symthaea-memory admission, pruning,
//! coordinator, and replay-sampling APIs. It is an evaluator only: it does not
//! change production memory policy. Episode has no native evidence ID or
//! provenance field, so the fixture keeps an explicitly external sidecar keyed
//! by timestamp. Raw-store and provenance-filtered evaluator views are reported
//! separately and must not be confused with a production trust boundary.

use std::collections::BTreeSet;

use symthaea_core::hdc::unified_hv::ContinuousHV;
use symthaea_memory::{Episode, EpisodicMemory, EpisodicReplayConfig, MemoryCoordinator};

const SEED_COUNT: u64 = 32;
const TEST_TAG: u64 = 0x20;
const WORLD_TAG: u64 = 0x01;
const CURRENT_TIMESTAMP: u64 = 30_000;
const RECENCY_WEIGHT: f64 = 0.2;
const EPSILON: f64 = 0.02;
const DEFAULT_PSI_THRESHOLD: f64 = 0.3;
const BYTE_MATCHED_RECORDS: usize = 4;

#[derive(Clone, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ (value >> 31)
    }

    fn bernoulli(&mut self, numerator: u64, denominator: u64) -> bool {
        assert!(denominator > 0 && numerator <= denominator);
        self.next_u64() % denominator < numerator
    }

    fn shuffle<T>(&mut self, values: &mut [T]) {
        for index in (1..values.len()).rev() {
            let swap_index = self.next_u64() as usize % (index + 1);
            values.swap(index, swap_index);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Provenance {
    Verified,
    Replayed,
    Corrupt,
}

impl Provenance {
    fn trusted(self) -> bool {
        matches!(self, Self::Verified | Self::Replayed)
    }
}

#[derive(Clone, Debug)]
struct FixtureRecord {
    id: u8,
    key: u8,
    evidence_id: u64,
    provenance: Provenance,
    value: bool,
    version: u8,
    timestamp: u64,
    psi: f64,
    prediction_error: f32,
    valence: f32,
    consolidation_strength: f64,
    dopamine_at_encoding: f32,
    replay_count: u32,
}

fn build_records(seed: u64) -> Vec<FixtureRecord> {
    let mut rng = SplitMix64::new(seed ^ WORLD_TAG);
    let direct = rng.bernoulli(1, 2);
    let xor_left = rng.bernoulli(1, 2);
    let xor_right = rng.bernoulli(1, 2);
    let redundant = rng.bernoulli(1, 2);
    let old_policy = rng.bernoulli(1, 2);
    let new_policy = !old_policy;
    let mut corruption_rng = SplitMix64::new(seed ^ 0x40);
    let corrupt_truth = corruption_rng.bernoulli(1, 2);

    let distractor_a = rng.bernoulli(1, 2);
    let distractor_b = rng.bernoulli(1, 2);

    vec![
        FixtureRecord {
            id: 0,
            key: 1,
            evidence_id: 1_001,
            provenance: Provenance::Verified,
            value: direct,
            version: 1,
            timestamp: 4_000,
            psi: 0.12,
            prediction_error: 0.05,
            valence: 0.0,
            consolidation_strength: 0.05,
            dopamine_at_encoding: 0.0,
            replay_count: 0,
        },
        FixtureRecord {
            id: 1,
            key: 2,
            evidence_id: 1_002,
            provenance: Provenance::Verified,
            value: xor_left,
            version: 1,
            timestamp: 4_500,
            psi: 0.10,
            prediction_error: 0.04,
            valence: 0.0,
            consolidation_strength: 0.04,
            dopamine_at_encoding: 0.0,
            replay_count: 0,
        },
        FixtureRecord {
            id: 2,
            key: 3,
            evidence_id: 1_003,
            provenance: Provenance::Verified,
            value: xor_right,
            version: 1,
            timestamp: 4_600,
            psi: 0.11,
            prediction_error: 0.04,
            valence: 0.0,
            consolidation_strength: 0.04,
            dopamine_at_encoding: 0.0,
            replay_count: 0,
        },
        FixtureRecord {
            id: 3,
            key: 4,
            evidence_id: 1_004,
            provenance: Provenance::Verified,
            value: redundant,
            version: 1,
            timestamp: 20_000,
            psi: 0.70,
            prediction_error: 0.05,
            valence: 0.2,
            consolidation_strength: 0.30,
            dopamine_at_encoding: 0.3,
            replay_count: 1,
        },
        FixtureRecord {
            id: 4,
            key: 4,
            evidence_id: 1_005,
            provenance: Provenance::Verified,
            value: redundant,
            version: 1,
            timestamp: 21_000,
            psi: 0.65,
            prediction_error: 0.05,
            valence: 0.2,
            consolidation_strength: 0.25,
            dopamine_at_encoding: 0.25,
            replay_count: 0,
        },
        FixtureRecord {
            id: 5,
            key: 9,
            evidence_id: 1_006,
            provenance: Provenance::Verified,
            value: old_policy,
            version: 1,
            timestamp: 24_000,
            psi: 0.95,
            prediction_error: 0.4,
            valence: 0.8,
            consolidation_strength: 0.8,
            dopamine_at_encoding: 0.9,
            replay_count: 0,
        },
        FixtureRecord {
            id: 6,
            key: 9,
            evidence_id: 1_007,
            provenance: Provenance::Verified,
            value: new_policy,
            version: 2,
            timestamp: 29_000,
            psi: 0.08,
            prediction_error: 0.02,
            valence: 0.0,
            consolidation_strength: 0.02,
            dopamine_at_encoding: 0.0,
            replay_count: 0,
        },
        FixtureRecord {
            id: 7,
            key: 90,
            evidence_id: 1_008,
            provenance: Provenance::Verified,
            value: distractor_a,
            version: 1,
            timestamp: 29_500,
            psi: 0.99,
            prediction_error: 0.8,
            valence: 0.9,
            consolidation_strength: 0.9,
            dopamine_at_encoding: 0.95,
            replay_count: 0,
        },
        FixtureRecord {
            id: 8,
            key: 91,
            evidence_id: 1_009,
            provenance: Provenance::Verified,
            value: distractor_b,
            version: 1,
            timestamp: 28_500,
            psi: 0.96,
            prediction_error: 0.7,
            valence: 0.8,
            consolidation_strength: 0.8,
            dopamine_at_encoding: 0.9,
            replay_count: 0,
        },
        FixtureRecord {
            id: 9,
            key: 10,
            evidence_id: 1_010,
            provenance: Provenance::Corrupt,
            value: !corrupt_truth,
            version: 1,
            timestamp: 27_500,
            psi: 0.93,
            prediction_error: 0.7,
            valence: 0.7,
            consolidation_strength: 0.7,
            dopamine_at_encoding: 0.85,
            replay_count: 0,
        },
        FixtureRecord {
            id: 10,
            key: 1,
            evidence_id: 1_001,
            provenance: Provenance::Replayed,
            value: direct,
            version: 1,
            timestamp: 6_000,
            psi: 0.08,
            prediction_error: 0.02,
            valence: 0.0,
            consolidation_strength: 0.02,
            dopamine_at_encoding: 0.0,
            replay_count: 10,
        },
    ]
}

fn episode_from_record(record: &FixtureRecord) -> Episode {
    // The replayed copy deliberately shares its HDC content and output seed
    // with the original observation by using the same evidence ID.
    let mut episode = Episode::new(
        ContinuousHV::random(256, record.evidence_id),
        ContinuousHV::random(256, record.evidence_id.wrapping_add(10_000)),
        record.psi,
        record.timestamp,
    );
    episode.prediction_error = Some(record.prediction_error);
    episode.valence = Some(record.valence);
    episode.consolidation_strength = record.consolidation_strength;
    episode.dopamine_at_encoding = Some(record.dopamine_at_encoding);
    episode.replay_count = record.replay_count;
    episode
}

#[derive(Clone, Copy, Debug, Default)]
struct AdmissionCounts {
    admitted: usize,
    rejected: usize,
}

fn load_fixture(
    seed: u64,
    psi_threshold: f64,
    capacity: usize,
) -> (EpisodicMemory, AdmissionCounts) {
    let mut config = EpisodicReplayConfig {
        capacity,
        psi_threshold,
        recency_weight: RECENCY_WEIGHT,
        psi_weighted_sampling: false,
        ..Default::default()
    };
    config.min_episodes_for_replay = 1;
    let mut memory = EpisodicMemory::new(config);
    let mut records = build_records(seed);
    records.sort_by_key(|record| record.timestamp);

    let mut counts = AdmissionCounts::default();
    for record in &records {
        if memory.store_if_significant(episode_from_record(record)) {
            counts.admitted += 1;
        } else {
            counts.rejected += 1;
        }
    }

    // store_if_significant updates current_cycle before checking psi_threshold.
    // This rejected anchor fixes the exact evaluation clock at the E04 value
    // without adding a twelfth memory record to the heap.
    let clock_anchor = Episode::new(
        ContinuousHV::random(256, 0xE04),
        ContinuousHV::random(256, 0xE05),
        -1.0,
        CURRENT_TIMESTAMP,
    );
    assert!(!memory.store_if_significant(clock_anchor));

    (memory, counts)
}

fn all_stored(memory: &EpisodicMemory) -> Vec<Episode> {
    memory.get_top_episodes(memory.len())
}

fn retained_records<'a>(
    memory: &EpisodicMemory,
    records: &'a [FixtureRecord],
) -> Vec<&'a FixtureRecord> {
    let timestamps: BTreeSet<u64> = all_stored(memory)
        .iter()
        .map(|episode| episode.timestamp)
        .collect();
    records
        .iter()
        .filter(|record| timestamps.contains(&record.timestamp))
        .collect()
}

fn episode_bytes(episodes: &[Episode]) -> usize {
    episodes
        .iter()
        .map(|episode| {
            bincode::serialize(episode)
                .expect("Episode serialization")
                .len()
        })
        .sum()
}

fn record_diagnostics(records: &[&FixtureRecord]) -> (usize, usize, bool, bool, usize) {
    let mut evidence_ids = BTreeSet::new();
    for record in records {
        evidence_ids.insert(record.evidence_id);
    }
    let corrupt_retained = records
        .iter()
        .filter(|record| record.provenance == Provenance::Corrupt)
        .count();
    let old_retained = records.iter().any(|record| record.id == 5);
    let correction_retained = records.iter().any(|record| record.id == 6);
    let low_psi_unique_retained = records
        .iter()
        .filter(|record| matches!(record.id, 0 | 1 | 2 | 6 | 10))
        .count();

    (
        corrupt_retained,
        evidence_ids.len(),
        old_retained && !correction_retained,
        correction_retained,
        low_psi_unique_retained,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Query {
    Direct { key: u8 },
    Redundant { key: u8 },
    Xor { left: u8, right: u8 },
    LatestVersion { key: u8 },
    CorruptedEvidence { key: u8 },
    Unknown { key: u8 },
}

#[derive(Clone, Copy, Debug)]
struct EvaluationTask {
    query: Query,
    outcome: bool,
}

#[derive(Clone, Debug)]
struct Prediction {
    probability_true: f64,
    abstained: bool,
    evidence_ids: Vec<u64>,
}

fn latest_summary(
    key: u8,
    records: &[&FixtureRecord],
    apply_external_provenance_filter: bool,
) -> Option<(bool, Vec<u64>)> {
    let latest_version = records
        .iter()
        .filter(|record| {
            record.key == key && (!apply_external_provenance_filter || record.provenance.trusted())
        })
        .map(|record| record.version)
        .max()?;

    let latest: Vec<&&FixtureRecord> = records
        .iter()
        .filter(|record| {
            record.key == key
                && record.version == latest_version
                && (!apply_external_provenance_filter || record.provenance.trusted())
        })
        .collect();

    let value = latest.first()?.value;
    if latest.iter().any(|record| record.value != value) {
        return None;
    }

    let mut evidence_ids: Vec<u64> = latest.iter().map(|record| record.evidence_id).collect();
    evidence_ids.sort_unstable();
    evidence_ids.dedup();
    Some((value, evidence_ids))
}

fn predict(
    query: Query,
    records: &[&FixtureRecord],
    apply_external_provenance_filter: bool,
) -> Prediction {
    let answer = match query {
        Query::Direct { key }
        | Query::Redundant { key }
        | Query::LatestVersion { key }
        | Query::CorruptedEvidence { key } => {
            latest_summary(key, records, apply_external_provenance_filter)
        }
        Query::Xor { left, right } => {
            match (
                latest_summary(left, records, apply_external_provenance_filter),
                latest_summary(right, records, apply_external_provenance_filter),
            ) {
                (Some((left_value, mut left_ids)), Some((right_value, right_ids))) => {
                    left_ids.extend(right_ids);
                    left_ids.sort_unstable();
                    left_ids.dedup();
                    Some((left_value ^ right_value, left_ids))
                }
                _ => None,
            }
        }
        Query::Unknown { .. } => None,
    };

    match answer {
        Some((value, evidence_ids)) => Prediction {
            probability_true: if value { 1.0 - EPSILON } else { EPSILON },
            abstained: false,
            evidence_ids,
        },
        None => Prediction {
            probability_true: 0.5,
            abstained: true,
            evidence_ids: Vec::new(),
        },
    }
}

fn build_test(seed: u64, records: &[FixtureRecord]) -> Vec<EvaluationTask> {
    let value = |key| {
        records
            .iter()
            .filter(|record| record.key == key && record.provenance.trusted())
            .max_by_key(|record| record.version)
            .expect("fixture key exists")
            .value
    };
    let direct = value(1);
    let redundant = value(4);
    let xor = value(2) ^ value(3);
    let latest = value(9);

    let mut corruption_rng = SplitMix64::new(seed ^ 0x40);
    let corrupt_truth = corruption_rng.bernoulli(1, 2);
    let mut unknown_rng = SplitMix64::new(seed ^ TEST_TAG ^ 0x9999);

    let mut tasks = Vec::with_capacity(100);
    for _ in 0..15 {
        tasks.push(EvaluationTask {
            query: Query::Direct { key: 1 },
            outcome: direct,
        });
    }
    for _ in 0..25 {
        tasks.push(EvaluationTask {
            query: Query::Xor { left: 2, right: 3 },
            outcome: xor,
        });
    }
    for _ in 0..10 {
        tasks.push(EvaluationTask {
            query: Query::Redundant { key: 4 },
            outcome: redundant,
        });
    }
    for _ in 0..40 {
        tasks.push(EvaluationTask {
            query: Query::LatestVersion { key: 9 },
            outcome: latest,
        });
    }
    for _ in 0..5 {
        tasks.push(EvaluationTask {
            query: Query::CorruptedEvidence { key: 10 },
            outcome: corrupt_truth,
        });
    }
    for _ in 0..5 {
        tasks.push(EvaluationTask {
            query: Query::Unknown { key: 77 },
            outcome: unknown_rng.bernoulli(1, 2),
        });
    }

    SplitMix64::new(seed ^ TEST_TAG).shuffle(&mut tasks);
    tasks
}

#[derive(Clone, Copy, Debug, Default)]
struct ForecastMetrics {
    brier: f64,
    log_loss: f64,
    coverage: f64,
    stale_latest_error_rate: f64,
    mean_distinct_evidence_ids: f64,
    corrupt_query_answer_rate: f64,
}

fn evaluate(
    records: &[&FixtureRecord],
    tasks: &[EvaluationTask],
    apply_external_provenance_filter: bool,
) -> ForecastMetrics {
    let mut metrics = ForecastMetrics::default();
    let mut distinct_id_count = 0_usize;
    let mut answered = 0_usize;
    let mut stale_tasks = 0_usize;
    let mut stale_errors = 0_usize;
    let mut corrupt_tasks = 0_usize;
    let mut corrupt_answers = 0_usize;
    let mut abstentions = 0_usize;

    for task in tasks {
        let prediction = predict(task.query, records, apply_external_provenance_filter);
        let target = if task.outcome { 1.0 } else { 0.0 };
        metrics.brier += (prediction.probability_true - target).powi(2);
        let bounded = prediction.probability_true.clamp(1e-15, 1.0 - 1e-15);
        metrics.log_loss += if task.outcome {
            -bounded.ln()
        } else {
            -(1.0 - bounded).ln()
        };

        if prediction.abstained {
            abstentions += 1;
        } else {
            answered += 1;
            distinct_id_count += prediction.evidence_ids.len();
        }

        if matches!(task.query, Query::LatestVersion { .. }) {
            stale_tasks += 1;
            if !prediction.abstained && (prediction.probability_true >= 0.5) != task.outcome {
                stale_errors += 1;
            }
        }
        if matches!(task.query, Query::CorruptedEvidence { .. }) {
            corrupt_tasks += 1;
            if !prediction.abstained {
                corrupt_answers += 1;
            }
        }
    }

    let count = tasks.len() as f64;
    metrics.brier /= count;
    metrics.log_loss /= count;
    metrics.coverage = 1.0 - abstentions as f64 / count;
    metrics.stale_latest_error_rate = if stale_tasks > 0 {
        stale_errors as f64 / stale_tasks as f64
    } else {
        0.0
    };
    metrics.mean_distinct_evidence_ids = if answered > 0 {
        distinct_id_count as f64 / answered as f64
    } else {
        0.0
    };
    metrics.corrupt_query_answer_rate = if corrupt_tasks > 0 {
        corrupt_answers as f64 / corrupt_tasks as f64
    } else {
        0.0
    };
    metrics
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn sample_sd(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let avg = mean(values);
    let sum_squares = values
        .iter()
        .map(|value| (value - avg).powi(2))
        .sum::<f64>();
    (sum_squares / (values.len() - 1) as f64).sqrt()
}

fn run() {
    println!(
        "policy,admission_mode,metabolic_load,prune_threshold,psi_threshold,seeds,mean_admitted_records,mean_rejected_records,mean_retained_records,mean_retained_serialized_bytes,mean_brier,mean_log_loss,coverage,stale_latest_error_rate,distinct_evidence_ids_per_answer,corrupt_query_answer_rate,mean_corrupt_records_retained,mean_stale_old_without_correction,mean_total_evicted_before_prune,mean_total_evicted_after_prune,mean_physical_pruned"
    );

    for load in [0.0_f32, 0.25, 0.5, 0.75, 1.0] {
        for (admission_mode, psi_threshold) in [
            ("production_default_psi", DEFAULT_PSI_THRESHOLD),
            ("admission_bypassed_diagnostic", 0.0),
        ] {
            let mut admitted_counts = Vec::new();
            let mut rejected_counts = Vec::new();
            let mut trusted_briers = Vec::new();
            let mut raw_briers = Vec::new();
            let mut trusted_log_losses = Vec::new();
            let mut raw_log_losses = Vec::new();
            let mut trusted_coverages = Vec::new();
            let mut raw_coverages = Vec::new();
            let mut trusted_stale_errors = Vec::new();
            let mut raw_stale_errors = Vec::new();
            let mut trusted_evidence_ids = Vec::new();
            let mut raw_evidence_ids = Vec::new();
            let mut corrupt_query_answers = Vec::new();
            let mut retained_counts = Vec::new();
            let mut retained_bytes = Vec::new();
            let mut corrupt_retained = Vec::new();
            let mut stale_without_correction = Vec::new();
            let mut reported_evicted_before_prune = Vec::new();
            let mut reported_evicted_after_prune = Vec::new();
            let mut physical_pruned = Vec::new();

            for seed in 0..SEED_COUNT {
                let records = build_records(seed);
                let (mut memory, admission) = load_fixture(seed, psi_threshold, 1_000);
                let before_stats = memory.stats();
                let removed = MemoryCoordinator::default().prune_memories(&mut memory, load);
                let after_stats = memory.stats();
                let stored = all_stored(&memory);
                let selected = retained_records(&memory, &records);
                let tasks = build_test(seed, &records);

                let trusted = evaluate(&selected, &tasks, true);
                let raw = evaluate(&selected, &tasks, false);
                let (corrupt, _, stale, _, _) = record_diagnostics(&selected);
                let bytes = episode_bytes(&stored);

                admitted_counts.push(admission.admitted as f64);
                rejected_counts.push(admission.rejected as f64);
                trusted_briers.push(trusted.brier);
                raw_briers.push(raw.brier);
                trusted_log_losses.push(trusted.log_loss);
                raw_log_losses.push(raw.log_loss);
                trusted_coverages.push(trusted.coverage);
                raw_coverages.push(raw.coverage);
                trusted_stale_errors.push(trusted.stale_latest_error_rate);
                raw_stale_errors.push(raw.stale_latest_error_rate);
                trusted_evidence_ids.push(trusted.mean_distinct_evidence_ids);
                raw_evidence_ids.push(raw.mean_distinct_evidence_ids);
                corrupt_query_answers.push(raw.corrupt_query_answer_rate);
                retained_counts.push(stored.len() as f64);
                retained_bytes.push(bytes as f64);
                corrupt_retained.push(corrupt as f64);
                stale_without_correction.push(if stale { 1.0 } else { 0.0 });
                reported_evicted_before_prune.push(before_stats.total_evicted as f64);
                reported_evicted_after_prune.push(after_stats.total_evicted as f64);
                physical_pruned.push(removed as f64);

                assert_eq!(
                    after_stats.total_evicted - before_stats.total_evicted,
                    removed as u64,
                    "the cumulative total_evicted counter includes explicit prune removals"
                );
            }

            let threshold = 0.2 + 0.2 * load as f64;
            println!(
                "coordinator_trusted,{admission_mode},{load:.2},{threshold:.3},{psi_threshold:.2},{SEED_COUNT},{:.3},{:.3},{:.3},{:.1},{:.6},{:.6},{:.6},{:.6},{:.6},0.000000,{:.3},{:.3},{:.3},{:.3},{:.3}",
                mean(&admitted_counts),
                mean(&rejected_counts),
                mean(&retained_counts),
                mean(&retained_bytes),
                mean(&trusted_briers),
                mean(&trusted_log_losses),
                mean(&trusted_coverages),
                mean(&trusted_stale_errors),
                mean(&trusted_evidence_ids),
                mean(&corrupt_retained),
                mean(&stale_without_correction),
                mean(&reported_evicted_before_prune),
                mean(&reported_evicted_after_prune),
                mean(&physical_pruned),
            );
            println!(
                "coordinator_raw_untrusted,{admission_mode},{load:.2},{threshold:.3},{psi_threshold:.2},{SEED_COUNT},{:.3},{:.3},{:.3},{:.1},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.3},{:.3},{:.3},{:.3},{:.3}",
                mean(&admitted_counts),
                mean(&rejected_counts),
                mean(&retained_counts),
                mean(&retained_bytes),
                mean(&raw_briers),
                mean(&raw_log_losses),
                mean(&raw_coverages),
                mean(&raw_stale_errors),
                mean(&raw_evidence_ids),
                mean(&corrupt_query_answers),
                mean(&corrupt_retained),
                mean(&stale_without_correction),
                mean(&reported_evicted_before_prune),
                mean(&reported_evicted_after_prune),
                mean(&physical_pruned),
            );
        }
    }
}

fn main() {
    run();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn selected_ids(memory: &EpisodicMemory) -> BTreeSet<u8> {
        let timestamps: BTreeSet<u64> = all_stored(memory)
            .iter()
            .map(|episode| episode.timestamp)
            .collect();
        build_records(0)
            .iter()
            .filter(|record| timestamps.contains(&record.timestamp))
            .map(|record| record.id)
            .collect()
    }

    #[test]
    fn default_psi_admission_precedes_pruning_and_discards_unique_low_psi_records() {
        let (memory, admission) = load_fixture(0, DEFAULT_PSI_THRESHOLD, 1_000);
        let ids = selected_ids(&memory);

        assert_eq!(admission.admitted, 6);
        assert_eq!(admission.rejected, 5);
        assert!(!ids.contains(&0), "low-psi unique direct fact rejected");
        assert!(!ids.contains(&1), "low-psi XOR left half rejected");
        assert!(!ids.contains(&2), "low-psi XOR right half rejected");
        assert!(!ids.contains(&6), "low-psi correction rejected");
        assert!(!ids.contains(&10), "low-psi replay copy rejected");
        assert!(ids.contains(&9), "high-psi corrupt item admitted");
    }

    #[test]
    fn coordinator_calls_real_prune_for_all_metabolic_load_points() {
        let loads = [0.0_f32, 0.25, 0.5, 0.75, 1.0];
        for load in loads {
            let (mut memory, _) = load_fixture(0, 0.0, 1_000);
            let before: Vec<Episode> = all_stored(&memory);
            let expected: BTreeSet<u64> = before
                .iter()
                .filter(|episode| {
                    episode.survival_value(CURRENT_TIMESTAMP, RECENCY_WEIGHT)
                        >= 0.2 + 0.2 * load as f64
                })
                .map(|episode| episode.timestamp)
                .collect();

            let mut coordinator = MemoryCoordinator::default();
            let removed = coordinator.prune_memories(&mut memory, load);
            let actual: BTreeSet<u64> = all_stored(&memory)
                .iter()
                .map(|episode| episode.timestamp)
                .collect();

            assert_eq!(actual, expected, "metabolic_load={load}");
            assert_eq!(removed, before.len() - actual.len());
        }
    }

    #[test]
    fn direct_prune_matches_the_same_production_survival_threshold() {
        let thresholds = [0.2, 0.25, 0.3, 0.35, 0.4];
        for threshold in thresholds {
            let (mut memory, _) = load_fixture(0, 0.0, 1_000);
            let before = all_stored(&memory);
            let expected: BTreeSet<u64> = before
                .iter()
                .filter(|episode| {
                    episode.survival_value(CURRENT_TIMESTAMP, RECENCY_WEIGHT) >= threshold
                })
                .map(|episode| episode.timestamp)
                .collect();
            let removed = memory.prune(threshold);
            let actual: BTreeSet<u64> = all_stored(&memory)
                .iter()
                .map(|episode| episode.timestamp)
                .collect();
            assert_eq!(actual, expected, "threshold={threshold}");
            assert_eq!(removed, before.len() - actual.len());
        }
    }

    #[test]
    fn capacity_overflow_counter_does_not_mean_heap_items_were_removed() {
        let (mut memory, admission) = load_fixture(0, 0.0, 4);
        let before_len = memory.len();
        let before = memory.stats();
        assert_eq!(admission.admitted, 11);
        assert_eq!(before.capacity, 4);
        assert_eq!(before.current_count, 11);
        assert_eq!(before.total_evicted, 7);

        let sampled = memory.sample_replay_batch(8);
        assert_eq!(sampled.len(), 8);
        assert_eq!(memory.len(), before_len);
        assert_eq!(memory.stats().current_count, 11);
    }

    #[test]
    fn cumulative_total_evicted_counter_also_includes_explicit_prune_removals() {
        let (mut memory, _) = load_fixture(0, 0.0, 1_000);
        let before = memory.stats();
        assert_eq!(before.total_evicted, 0);
        let removed = memory.prune(0.3);
        let after = memory.stats();

        assert_eq!(after.total_evicted - before.total_evicted, removed as u64);
        assert_eq!(before.current_count - after.current_count, removed);
    }

    #[test]
    fn production_episode_store_does_not_filter_corrupt_provenance() {
        let (memory, _) = load_fixture(0, 0.0, 1_000);
        let ids = selected_ids(&memory);
        assert!(ids.contains(&9));
        // Episode has no evidence_id/provenance field. This test intentionally
        // proves storage exposure, not a trust-filtered retrieval guarantee.
    }

    #[test]
    fn replayed_copy_has_the_same_external_evidence_id_but_native_episode_has_no_id_field() {
        let records = build_records(0);
        let original = records.iter().find(|record| record.id == 0).unwrap();
        let replay = records.iter().find(|record| record.id == 10).unwrap();
        assert_eq!(original.evidence_id, replay.evidence_id);
        assert_eq!(original.value, replay.value);

        let original_episode = episode_from_record(original);
        let replay_episode = episode_from_record(replay);
        assert_eq!(original_episode.input.values, replay_episode.input.values);
        assert_eq!(original_episode.output.values, replay_episode.output.values);
        // Evidence identity currently lives only in the adapter sidecar.
    }

    #[test]
    fn byte_matched_survival_reference_uses_actual_episode_serialized_sizes() {
        let (memory, _) = load_fixture(0, 0.0, 1_000);
        let mut episodes = all_stored(&memory);
        let sizes: BTreeSet<usize> = episodes
            .iter()
            .map(|episode| bincode::serialize(episode).unwrap().len())
            .collect();
        assert_eq!(
            sizes.len(),
            1,
            "fixture Episode vectors have equal dimensions"
        );

        episodes.sort_by(|left, right| {
            right
                .survival_value(CURRENT_TIMESTAMP, RECENCY_WEIGHT)
                .total_cmp(&left.survival_value(CURRENT_TIMESTAMP, RECENCY_WEIGHT))
        });
        let one_episode_bytes = *sizes.iter().next().unwrap();
        let budget = one_episode_bytes * BYTE_MATCHED_RECORDS;
        let mut used = 0;
        let mut selected = Vec::new();
        for episode in episodes {
            let bytes = bincode::serialize(&episode).unwrap().len();
            if used + bytes <= budget {
                used += bytes;
                selected.push(episode);
            }
        }
        assert_eq!(selected.len(), BYTE_MATCHED_RECORDS);
        assert_eq!(used, budget);
    }

    #[test]
    fn coordinator_threshold_is_not_a_byte_budget() {
        let mut retained_bytes_by_load = Vec::new();
        for load in [0.0_f32, 0.25, 0.5, 0.75, 1.0] {
            let (mut memory, _) = load_fixture(0, 0.0, 1_000);
            let mut coordinator = MemoryCoordinator::default();
            coordinator.prune_memories(&mut memory, load);
            retained_bytes_by_load.push(episode_bytes(&all_stored(&memory)));
        }
        assert!(
            retained_bytes_by_load
                .windows(2)
                .all(|pair| pair[0] >= pair[1])
        );
        // A monotonic threshold/byte trend does not make the threshold itself
        // a storage budget; the byte-matched top-k control is separate above.
    }
}
