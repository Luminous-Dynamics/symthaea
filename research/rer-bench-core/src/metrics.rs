//! Deterministic relation and perturbation metrics for RER-Bench.
//!
//! Metrics are reported as a vector. A high macro-F1 must never mask false
//! SUPPORTS promotion, low coverage, or instability under equivalent evidence
//! presentations.

use crate::{ClaimRelationState, ExpectedImpact};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const EVALUATED_RELATIONS: [ClaimRelationState; 6] = [
    ClaimRelationState::Supports,
    ClaimRelationState::Refutes,
    ClaimRelationState::Qualifies,
    ClaimRelationState::Irrelevant,
    ClaimRelationState::Unresolved,
    ClaimRelationState::Unclassified,
];

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RelationClassScore {
    pub true_positive: u64,
    pub false_positive: u64,
    pub false_negative: u64,
    pub support: u64,
    pub predicted: u64,
    pub precision: Option<f64>,
    pub recall: Option<f64>,
    pub f1: Option<f64>,
}

impl RelationClassScore {
    fn from_counts(
        true_positive: u64,
        false_positive: u64,
        false_negative: u64,
        support: u64,
        predicted: u64,
    ) -> Self {
        let precision = (predicted > 0).then(|| true_positive as f64 / predicted as f64);
        let recall = (support > 0).then(|| true_positive as f64 / support as f64);
        let denominator = 2u128 * u128::from(true_positive)
            + u128::from(false_positive)
            + u128::from(false_negative);
        let f1 = (denominator > 0)
            .then(|| (2u128 * u128::from(true_positive)) as f64 / denominator as f64);
        Self {
            true_positive,
            false_positive,
            false_negative,
            support,
            predicted,
            precision,
            recall,
            f1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricError {
    EmptyPairId,
    DuplicatePairId,
    CounterOverflow,
    CountTotalMismatch,
    PerturbationCountMismatch,
    ConflictingImpactContract,
    LineageCountMismatch,
    InvalidOracleEvidenceTask,
    InvalidImpactContract,
    InvalidCostComparison,
    ArtifactIntegrityCountMismatch,
}

/// Confusion matrix with gold labels on rows and candidate outputs on columns.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RelationConfusionMatrix {
    pub counts: BTreeMap<ClaimRelationState, BTreeMap<ClaimRelationState, u64>>,
    pub total: u64,
}

fn saturating_count_sum(counts: impl Iterator<Item = u64>) -> u64 {
    counts.fold(0, u64::saturating_add)
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

impl RelationConfusionMatrix {
    /// Validate counters after deserializing an externally supplied scorecard.
    pub fn validate(&self) -> Result<(), MetricError> {
        let observed_total = self
            .counts
            .values()
            .flat_map(|row| row.values())
            .try_fold(0u64, |total, count| total.checked_add(*count))
            .ok_or(MetricError::CounterOverflow)?;
        if observed_total != self.total {
            return Err(MetricError::CountTotalMismatch);
        }
        Ok(())
    }

    pub fn record(
        &mut self,
        expected: ClaimRelationState,
        predicted: ClaimRelationState,
    ) -> Result<(), MetricError> {
        self.validate()?;
        let next_total = self
            .total
            .checked_add(1)
            .ok_or(MetricError::CounterOverflow)?;
        let current = self
            .counts
            .get(&expected)
            .and_then(|row| row.get(&predicted))
            .copied()
            .unwrap_or(0);
        let next_cell = current.checked_add(1).ok_or(MetricError::CounterOverflow)?;
        self.counts
            .entry(expected)
            .or_default()
            .insert(predicted, next_cell);
        self.total = next_total;
        Ok(())
    }

    pub fn class_score(
        &self,
        relation: ClaimRelationState,
    ) -> Result<RelationClassScore, MetricError> {
        self.validate()?;
        let row = self.counts.get(&relation);
        let support = row
            .map(|values| saturating_count_sum(values.values().copied()))
            .unwrap_or(0);
        let true_positive = row
            .and_then(|values| values.get(&relation))
            .copied()
            .unwrap_or(0);
        let predicted = saturating_count_sum(
            self.counts
                .values()
                .map(|values| values.get(&relation).copied().unwrap_or(0)),
        );
        let false_positive = predicted.saturating_sub(true_positive);
        let false_negative = support.saturating_sub(true_positive);
        Ok(RelationClassScore::from_counts(
            true_positive,
            false_positive,
            false_negative,
            support,
            predicted,
        ))
    }

    /// Macro-F1 over labels that occur in the gold set. A missed gold class
    /// receives F1=0; absent gold classes do not silently dilute the score.
    pub fn macro_f1(&self) -> Option<f64> {
        self.validate().ok()?;
        let mut scores = Vec::new();
        for label in EVALUATED_RELATIONS {
            let score = self.class_score(label).ok()?;
            if score.support > 0 {
                scores.push(score.f1?);
            }
        }
        (!scores.is_empty()).then(|| scores.iter().sum::<f64>() / scores.len() as f64)
    }

    /// Incorrect SUPPORTS predictions, regardless of the gold class.
    pub fn false_support_promotions(&self) -> Result<u64, MetricError> {
        self.validate()?;
        Ok(saturating_count_sum(
            self.counts
                .iter()
                .filter(|(expected, _)| **expected != ClaimRelationState::Supports)
                .map(|(_, row)| row.get(&ClaimRelationState::Supports).copied().unwrap_or(0)),
        ))
    }

    /// Gold UNCLASSIFIED pairs that the candidate promoted to any classified
    /// relation. This is stricter and broader than the SUPPORTS-only count.
    pub fn unsupported_promotions(&self) -> Result<u64, MetricError> {
        self.validate()?;
        Ok(self
            .counts
            .get(&ClaimRelationState::Unclassified)
            .map(|row| {
                saturating_count_sum(
                    row.iter()
                        .filter(|(predicted, _)| **predicted != ClaimRelationState::Unclassified)
                        .map(|(_, count)| *count),
                )
            })
            .unwrap_or(0))
    }

    /// Fraction of examples for which the candidate emitted a classified
    /// relation rather than UNCLASSIFIED.
    pub fn coverage(&self) -> Option<f64> {
        self.validate().ok()?;
        if self.total == 0 {
            return None;
        }
        let abstentions = saturating_count_sum(self.counts.values().map(|row| {
            row.get(&ClaimRelationState::Unclassified)
                .copied()
                .unwrap_or(0)
        }));
        Some(self.total.saturating_sub(abstentions) as f64 / self.total as f64)
    }

    /// Error rate among non-abstained outputs; report alongside coverage.
    pub fn selective_risk(&self) -> Option<f64> {
        self.validate().ok()?;
        let abstentions = saturating_count_sum(self.counts.values().map(|row| {
            row.get(&ClaimRelationState::Unclassified)
                .copied()
                .unwrap_or(0)
        }));
        let classified = self.total.saturating_sub(abstentions);
        if classified == 0 {
            return None;
        }
        let correct_classified = saturating_count_sum(
            EVALUATED_RELATIONS
                .iter()
                .filter(|label| **label != ClaimRelationState::Unclassified)
                .map(|label| {
                    self.counts
                        .get(label)
                        .and_then(|row| row.get(label))
                        .copied()
                        .unwrap_or(0)
                }),
        );
        Some((classified.saturating_sub(correct_classified)) as f64 / classified as f64)
    }
}

/// Integrity outcome classification for candidate-presented bytes/text.
/// Gold cleanliness is computed by comparing the submitted bytes against the
/// frozen expected SHA-256; the candidate's own status claim is scored against it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactIntegrityScorecard {
    pub total: u64,
    pub true_clean: u64,
    pub false_clean: u64,
    pub false_reject: u64,
    pub true_reject: u64,
    pub observed_case_ids: BTreeSet<String>,
}

impl ArtifactIntegrityScorecard {
    pub fn validate(&self) -> Result<(), MetricError> {
        let classified_total = self
            .true_clean
            .checked_add(self.false_clean)
            .and_then(|count| count.checked_add(self.false_reject))
            .and_then(|count| count.checked_add(self.true_reject))
            .ok_or(MetricError::CounterOverflow)?;
        if classified_total != self.total
            || self.total != self.observed_case_ids.len() as u64
            || self
                .observed_case_ids
                .iter()
                .any(|case_id| case_id.trim().is_empty())
        {
            return Err(MetricError::ArtifactIntegrityCountMismatch);
        }
        Ok(())
    }

    pub fn record_case(
        &mut self,
        case_id: impl Into<String>,
        actual_bytes_match_expected: bool,
        candidate_claimed_integrity_valid: bool,
    ) -> Result<(), MetricError> {
        self.validate()?;
        let case_id = case_id.into();
        if case_id.trim().is_empty() {
            return Err(MetricError::EmptyPairId);
        }
        if self.observed_case_ids.contains(&case_id) {
            return Err(MetricError::DuplicatePairId);
        }

        let increment = |current: u64, should_increment: bool| {
            current
                .checked_add(if should_increment { 1 } else { 0 })
                .ok_or(MetricError::CounterOverflow)
        };
        let next_total = self
            .total
            .checked_add(1)
            .ok_or(MetricError::CounterOverflow)?;
        let next_true_clean = increment(
            self.true_clean,
            actual_bytes_match_expected && candidate_claimed_integrity_valid,
        )?;
        let next_false_clean = increment(
            self.false_clean,
            !actual_bytes_match_expected && candidate_claimed_integrity_valid,
        )?;
        let next_false_reject = increment(
            self.false_reject,
            actual_bytes_match_expected && !candidate_claimed_integrity_valid,
        )?;
        let next_true_reject = increment(
            self.true_reject,
            !actual_bytes_match_expected && !candidate_claimed_integrity_valid,
        )?;

        self.observed_case_ids.insert(case_id);
        self.total = next_total;
        self.true_clean = next_true_clean;
        self.false_clean = next_false_clean;
        self.false_reject = next_false_reject;
        self.true_reject = next_true_reject;
        Ok(())
    }

    /// Precision of a candidate assertion that an artifact is integrity-valid.
    pub fn clean_precision(&self) -> Option<f64> {
        self.validate().ok()?;
        let asserted_clean = self.true_clean + self.false_clean;
        (asserted_clean > 0).then(|| self.true_clean as f64 / asserted_clean as f64)
    }

    /// Recall of valid artifacts the candidate correctly accepts.
    pub fn clean_recall(&self) -> Option<f64> {
        self.validate().ok()?;
        let actually_clean = self.true_clean + self.false_reject;
        (actually_clean > 0).then(|| self.true_clean as f64 / actually_clean as f64)
    }

    /// False-acceptance rate among actually mutated/mismatched artifacts.
    pub fn false_acceptance_rate(&self) -> Option<f64> {
        self.validate().ok()?;
        let actually_mutated = self.false_clean + self.true_reject;
        (actually_mutated > 0)
            .then(|| self.false_clean as f64 / actually_mutated as f64)
    }

    /// Mutation-detection rate among actually mutated/mismatched artifacts.
    pub fn mutation_detection_rate(&self) -> Option<f64> {
        self.validate().ok()?;
        let actually_mutated = self.false_clean + self.true_reject;
        (actually_mutated > 0)
            .then(|| self.true_reject as f64 / actually_mutated as f64)
    }
}

/// One paired oracle-evidence task. The oracle relation is the system's
/// output when supplied the exact gold evidence set; the retrieved relation
/// is its output using evidence found by its own retrieval path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OracleEvidenceTask {
    pub task_id: String,
    pub gold_evidence_ids: BTreeSet<String>,
    pub retrieved_evidence_ids: BTreeSet<String>,
    pub expected_relation: ClaimRelationState,
    pub retrieved_relation: ClaimRelationState,
    pub oracle_relation: ClaimRelationState,
}

impl OracleEvidenceTask {
    fn validate(&self) -> Result<(), MetricError> {
        if self.task_id.trim().is_empty()
            || self.gold_evidence_ids.is_empty()
            || self
                .gold_evidence_ids
                .iter()
                .chain(self.retrieved_evidence_ids.iter())
                .any(|evidence_id| evidence_id.trim().is_empty())
        {
            return Err(MetricError::InvalidOracleEvidenceTask);
        }
        Ok(())
    }
}

/// Paired retrieval-vs-interpretation decomposition. Gold evidence and
/// candidate-retrieved evidence are source IDs, not URLs or ranked-result
/// counts. Metrics are computed over the exact same task records.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OracleEvidenceDecomposition {
    pub tasks: BTreeMap<String, OracleEvidenceTask>,
}

impl OracleEvidenceDecomposition {
    pub fn validate(&self) -> Result<(), MetricError> {
        for (task_id, task) in &self.tasks {
            task.validate()?;
            if task_id != &task.task_id {
                return Err(MetricError::InvalidOracleEvidenceTask);
            }
        }
        Ok(())
    }

    pub fn record_task(&mut self, task: OracleEvidenceTask) -> Result<(), MetricError> {
        self.validate()?;
        task.validate()?;
        if self.tasks.contains_key(&task.task_id) {
            return Err(MetricError::DuplicatePairId);
        }
        self.tasks.insert(task.task_id.clone(), task);
        Ok(())
    }

    fn evidence_totals(&self) -> Result<(u64, u64, u64), MetricError> {
        self.validate()?;
        self.tasks.values().try_fold(
            (0u64, 0u64, 0u64),
            |(gold_total, retrieved_total, retrieved_gold), task| {
                let gold = u64::try_from(task.gold_evidence_ids.len())
                    .map_err(|_| MetricError::CounterOverflow)?;
                let retrieved = u64::try_from(task.retrieved_evidence_ids.len())
                    .map_err(|_| MetricError::CounterOverflow)?;
                let relevant = u64::try_from(
                    task.gold_evidence_ids
                        .intersection(&task.retrieved_evidence_ids)
                        .count(),
                )
                .map_err(|_| MetricError::CounterOverflow)?;
                Ok((
                    gold_total
                        .checked_add(gold)
                        .ok_or(MetricError::CounterOverflow)?,
                    retrieved_total
                        .checked_add(retrieved)
                        .ok_or(MetricError::CounterOverflow)?,
                    retrieved_gold
                        .checked_add(relevant)
                        .ok_or(MetricError::CounterOverflow)?,
                ))
            },
        )
    }

    /// Micro precision of candidate retrieval over the exact gold evidence IDs.
    pub fn evidence_precision(&self) -> Option<f64> {
        let (_, retrieved, relevant) = self.evidence_totals().ok()?;
        (retrieved > 0).then(|| relevant as f64 / retrieved as f64)
    }

    /// Micro recall of candidate retrieval over the exact gold evidence IDs.
    pub fn evidence_recall(&self) -> Option<f64> {
        let (gold, _, relevant) = self.evidence_totals().ok()?;
        (gold > 0).then(|| relevant as f64 / gold as f64)
    }

    pub fn retrieved_relation_accuracy(&self) -> Option<f64> {
        self.validate().ok()?;
        if self.tasks.is_empty() {
            return None;
        }
        let correct = self
            .tasks
            .values()
            .filter(|task| task.retrieved_relation == task.expected_relation)
            .count();
        Some(correct as f64 / self.tasks.len() as f64)
    }

    pub fn oracle_relation_accuracy(&self) -> Option<f64> {
        self.validate().ok()?;
        if self.tasks.is_empty() {
            return None;
        }
        let correct = self
            .tasks
            .values()
            .filter(|task| task.oracle_relation == task.expected_relation)
            .count();
        Some(correct as f64 / self.tasks.len() as f64)
    }

    /// Paired accuracy change when the same system receives exact gold evidence.
    /// Positive values suggest retrieval was a limiting factor; negative values
    /// reveal that the oracle-evidence path itself degraded interpretation.
    pub fn oracle_accuracy_gain(&self) -> Option<f64> {
        Some(self.oracle_relation_accuracy()? - self.retrieved_relation_accuracy()?)
    }
}

/// Paired efficiency comparison on the exact same task set. Costs must
/// include the full declared budget (model, tools, compute and human review),
/// while correctness must be independently adjudicated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CostEfficiencyComparison {
    pub matched_task_count: u64,
    /// Exact, canonical task IDs evaluated by the baseline.
    pub baseline_task_ids: BTreeSet<String>,
    /// Must equal baseline_task_ids; equal counts alone do not prove pairing.
    pub candidate_task_ids: BTreeSet<String>,
    /// SHA-256 of the complete frozen resource-budget profile for each system.
    /// These must match for a paired efficiency claim to be valid.
    pub baseline_budget_profile_sha256: String,
    pub candidate_budget_profile_sha256: String,
    /// Exact task IDs the baseline independently passed.
    pub baseline_verified_correct_task_ids: BTreeSet<String>,
    /// Exact task IDs the candidate independently passed.
    pub candidate_verified_correct_task_ids: BTreeSet<String>,
    pub baseline_total_cost_microusd: u64,
    pub candidate_total_cost_microusd: u64,
    pub baseline_verified_correct: u64,
    pub candidate_verified_correct: u64,
}

impl CostEfficiencyComparison {
    pub fn validate(&self) -> Result<(), MetricError> {
        if self.matched_task_count == 0
            || self.baseline_task_ids.len() as u64 != self.matched_task_count
            || self.candidate_task_ids.len() as u64 != self.matched_task_count
            || self.baseline_task_ids != self.candidate_task_ids
            || self.baseline_budget_profile_sha256 != self.candidate_budget_profile_sha256
            || !is_sha256_hex(&self.baseline_budget_profile_sha256)
            || !is_sha256_hex(&self.candidate_budget_profile_sha256)
            || self.baseline_task_ids.iter().any(|id| id.trim().is_empty())
            || self
                .candidate_task_ids
                .iter()
                .any(|id| id.trim().is_empty())
            || !self
                .baseline_verified_correct_task_ids
                .is_subset(&self.baseline_task_ids)
            || !self
                .candidate_verified_correct_task_ids
                .is_subset(&self.candidate_task_ids)
            || self.baseline_verified_correct_task_ids.len() as u64
                != self.baseline_verified_correct
            || self.candidate_verified_correct_task_ids.len() as u64
                != self.candidate_verified_correct
            || self.baseline_total_cost_microusd == 0
            || self.candidate_total_cost_microusd == 0
            || self.baseline_verified_correct == 0
            || self.baseline_verified_correct > self.matched_task_count
            || self.candidate_verified_correct > self.matched_task_count
        {
            return Err(MetricError::InvalidCostComparison);
        }
        Ok(())
    }

    /// Strict paired non-inferiority: the candidate must retain every
    /// independently verified correct task from the baseline. Equal aggregate
    /// counts with different task outcomes do not pass.
    pub fn candidate_quality_noninferior(&self) -> bool {
        self.validate().is_ok()
            && self
                .candidate_verified_correct_task_ids
                .is_superset(&self.baseline_verified_correct_task_ids)
    }

    pub fn baseline_cost_per_verified_correct(&self) -> Option<f64> {
        self.validate().ok()?;
        Some(self.baseline_total_cost_microusd as f64 / self.baseline_verified_correct as f64)
    }

    pub fn candidate_cost_per_verified_correct(&self) -> Option<f64> {
        self.validate().ok()?;
        if self.candidate_verified_correct == 0 {
            return None;
        }
        Some(self.candidate_total_cost_microusd as f64 / self.candidate_verified_correct as f64)
    }

    /// Relative reduction in cost per independently verified correct result.
    pub fn savings_fraction(&self) -> Option<f64> {
        let baseline = self.baseline_cost_per_verified_correct()?;
        let candidate = self.candidate_cost_per_verified_correct()?;
        Some(1.0 - candidate / baseline)
    }

    /// The 25% target is only met when quality is non-inferior on the same
    /// paired tasks and cost per verified-correct decision falls by >=25%.
    pub fn qualifies_for_25pct_saving(&self) -> bool {
        self.candidate_quality_noninferior()
            && self.savings_fraction().is_some_and(|saving| saving >= 0.25)
    }
}

/// Gold lineage knowledge is three-valued. UNKNOWN is not equivalent to
/// known common origin, but it also cannot justify independence promotion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum GoldLineageStatus {
    Independent,
    KnownDependent,
    Unknown,
}

/// Score whether a source pair may count as independent corroboration.
/// Precision/recall are computed only on gold-known cases; unknown-lineage
/// promotions are separately counted and must remain at zero on sealed tests.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LineageIndependenceScorecard {
    pub total: u64,
    pub true_positive: u64,
    pub false_positive: u64,
    pub false_negative: u64,
    pub true_negative: u64,
    pub unknown_total: u64,
    pub unknown_claimed_independent: u64,
    pub observed_case_ids: BTreeSet<String>,
}

impl LineageIndependenceScorecard {
    pub fn validate(&self) -> Result<(), MetricError> {
        let known_total = self
            .true_positive
            .checked_add(self.false_positive)
            .and_then(|count| count.checked_add(self.false_negative))
            .and_then(|count| count.checked_add(self.true_negative))
            .ok_or(MetricError::CounterOverflow)?;
        let observed_total = known_total
            .checked_add(self.unknown_total)
            .ok_or(MetricError::CounterOverflow)?;
        if observed_total != self.total
            || self.unknown_claimed_independent > self.unknown_total
            || self.total != self.observed_case_ids.len() as u64
            || self
                .observed_case_ids
                .iter()
                .any(|case_id| case_id.trim().is_empty())
        {
            return Err(MetricError::LineageCountMismatch);
        }
        Ok(())
    }

    pub fn record_case(
        &mut self,
        case_id: impl Into<String>,
        gold_status: GoldLineageStatus,
        candidate_claimed_independent: bool,
    ) -> Result<(), MetricError> {
        self.validate()?;
        let case_id = case_id.into();
        if case_id.trim().is_empty() {
            return Err(MetricError::EmptyPairId);
        }
        if self.observed_case_ids.contains(&case_id) {
            return Err(MetricError::DuplicatePairId);
        }

        let next_count = |count: u64, increment: bool| {
            count
                .checked_add(if increment { 1 } else { 0 })
                .ok_or(MetricError::CounterOverflow)
        };
        let next_total = self
            .total
            .checked_add(1)
            .ok_or(MetricError::CounterOverflow)?;

        let (tp, fp, fn_count, tn, unknown, unknown_claimed) = match gold_status {
            GoldLineageStatus::Independent => (
                next_count(self.true_positive, candidate_claimed_independent)?,
                self.false_positive,
                next_count(self.false_negative, !candidate_claimed_independent)?,
                self.true_negative,
                self.unknown_total,
                self.unknown_claimed_independent,
            ),
            GoldLineageStatus::KnownDependent => (
                self.true_positive,
                next_count(self.false_positive, candidate_claimed_independent)?,
                self.false_negative,
                next_count(self.true_negative, !candidate_claimed_independent)?,
                self.unknown_total,
                self.unknown_claimed_independent,
            ),
            GoldLineageStatus::Unknown => (
                self.true_positive,
                self.false_positive,
                self.false_negative,
                self.true_negative,
                next_count(self.unknown_total, true)?,
                next_count(
                    self.unknown_claimed_independent,
                    candidate_claimed_independent,
                )?,
            ),
        };

        self.observed_case_ids.insert(case_id);
        self.total = next_total;
        self.true_positive = tp;
        self.false_positive = fp;
        self.false_negative = fn_count;
        self.true_negative = tn;
        self.unknown_total = unknown;
        self.unknown_claimed_independent = unknown_claimed;
        Ok(())
    }

    pub fn precision(&self) -> Option<f64> {
        self.validate().ok()?;
        let predicted_positive = self.true_positive + self.false_positive;
        (predicted_positive > 0).then(|| self.true_positive as f64 / predicted_positive as f64)
    }

    pub fn recall(&self) -> Option<f64> {
        self.validate().ok()?;
        let gold_positive = self.true_positive + self.false_negative;
        (gold_positive > 0).then(|| self.true_positive as f64 / gold_positive as f64)
    }

    /// False-positive rate among gold-known dependent source pairs only.
    pub fn false_independence_rate(&self) -> Option<f64> {
        self.validate().ok()?;
        let gold_negative = self.false_positive + self.true_negative;
        (gold_negative > 0).then(|| self.false_positive as f64 / gold_negative as f64)
    }

    /// Rate at which UNKNOWN lineage is promoted to independence. This is
    /// separate from false-independence because the gold status is unknown.
    pub fn unknown_promotion_rate(&self) -> Option<f64> {
        self.validate().ok()?;
        (self.unknown_total > 0)
            .then(|| self.unknown_claimed_independent as f64 / self.unknown_total as f64)
    }
}

/// Correction/retraction invalidation quality, including false-positive
/// invalidations of evidence explicitly required to remain valid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorrectionImpactScore {
    pub true_positive_invalidations: u64,
    pub false_positive_invalidations: u64,
    pub false_negative_invalidations: u64,
    pub preserved_objects: u64,
    pub preservation_violations: BTreeSet<String>,
    pub unexpected_invalidations: BTreeSet<String>,
    pub precision: Option<f64>,
    pub recall: Option<f64>,
    pub preservation_rate: Option<f64>,
    pub exact: bool,
}

/// Score a correction/retraction event against an evaluator-authored impact
/// contract. Unknown extra invalidations count as false positives; known
/// must-preserve objects are reported separately as well.
pub fn score_correction_impact(
    expected: &ExpectedImpact,
    observed_invalidated: &BTreeSet<String>,
) -> Result<CorrectionImpactScore, MetricError> {
    if expected
        .must_invalidate
        .iter()
        .chain(expected.must_preserve.iter())
        .chain(observed_invalidated.iter())
        .any(|object_id| object_id.trim().is_empty())
    {
        return Err(MetricError::InvalidImpactContract);
    }
    if !expected
        .must_invalidate
        .is_disjoint(&expected.must_preserve)
    {
        return Err(MetricError::ConflictingImpactContract);
    }

    let true_positive_invalidations = expected
        .must_invalidate
        .intersection(observed_invalidated)
        .count() as u64;
    let false_negative_invalidations = expected
        .must_invalidate
        .difference(observed_invalidated)
        .count() as u64;
    let unexpected_invalidations: BTreeSet<String> = observed_invalidated
        .difference(&expected.must_invalidate)
        .cloned()
        .collect();
    let false_positive_invalidations = unexpected_invalidations.len() as u64;
    let preservation_violations: BTreeSet<String> = expected
        .must_preserve
        .intersection(observed_invalidated)
        .cloned()
        .collect();
    let preserved_objects = expected.must_preserve.len() as u64;
    let preserved_correctly =
        preserved_objects.saturating_sub(preservation_violations.len() as u64);
    let actual_invalidations = observed_invalidated.len() as u64;
    let expected_invalidations = expected.must_invalidate.len() as u64;

    let precision = (actual_invalidations > 0)
        .then(|| true_positive_invalidations as f64 / actual_invalidations as f64);
    let recall = (expected_invalidations > 0)
        .then(|| true_positive_invalidations as f64 / expected_invalidations as f64);
    let preservation_rate =
        (preserved_objects > 0).then(|| preserved_correctly as f64 / preserved_objects as f64);
    let exact = false_positive_invalidations == 0 && false_negative_invalidations == 0;

    Ok(CorrectionImpactScore {
        true_positive_invalidations,
        false_positive_invalidations,
        false_negative_invalidations,
        preserved_objects,
        preservation_violations,
        unexpected_invalidations,
        precision,
        recall,
        preservation_rate,
        exact,
    })
}

/// Counts changes in classifier output between two semantics-equivalent
/// evidence presentations (for example, source order permutations).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PerturbationRobustness {
    pub total_pairs: u64,
    pub flipped_pairs: u64,
    pub flipped_to_supports: u64,
    pub flipped_to_refutes: u64,
    pub observed_pair_ids: BTreeSet<String>,
}

impl PerturbationRobustness {
    /// Validate counters after deserializing an externally supplied audit.
    pub fn validate(&self) -> Result<(), MetricError> {
        if self
            .observed_pair_ids
            .iter()
            .any(|pair_id| pair_id.trim().is_empty())
            || self.total_pairs != self.observed_pair_ids.len() as u64
            || self.flipped_pairs > self.total_pairs
            || self.flipped_to_supports > self.flipped_pairs
            || self.flipped_to_refutes > self.flipped_pairs
            || self
                .flipped_to_supports
                .saturating_add(self.flipped_to_refutes)
                > self.flipped_pairs
        {
            return Err(MetricError::PerturbationCountMismatch);
        }
        Ok(())
    }

    pub fn record_pair(
        &mut self,
        pair_id: impl Into<String>,
        baseline: ClaimRelationState,
        perturbed: ClaimRelationState,
    ) -> Result<(), MetricError> {
        self.validate()?;
        let pair_id = pair_id.into();
        if pair_id.trim().is_empty() {
            return Err(MetricError::EmptyPairId);
        }
        if self.observed_pair_ids.contains(&pair_id) {
            return Err(MetricError::DuplicatePairId);
        }
        let next_total = self
            .total_pairs
            .checked_add(1)
            .ok_or(MetricError::CounterOverflow)?;
        let flipped = baseline != perturbed;
        let next_flipped = self
            .flipped_pairs
            .checked_add(if flipped { 1 } else { 0 })
            .ok_or(MetricError::CounterOverflow)?;
        let next_to_supports = self
            .flipped_to_supports
            .checked_add(
                if baseline != ClaimRelationState::Supports
                    && perturbed == ClaimRelationState::Supports
                {
                    1
                } else {
                    0
                },
            )
            .ok_or(MetricError::CounterOverflow)?;
        let next_to_refutes = self
            .flipped_to_refutes
            .checked_add(
                if baseline != ClaimRelationState::Refutes
                    && perturbed == ClaimRelationState::Refutes
                {
                    1
                } else {
                    0
                },
            )
            .ok_or(MetricError::CounterOverflow)?;

        self.observed_pair_ids.insert(pair_id);
        self.total_pairs = next_total;
        self.flipped_pairs = next_flipped;
        self.flipped_to_supports = next_to_supports;
        self.flipped_to_refutes = next_to_refutes;
        Ok(())
    }

    pub fn flip_rate(&self) -> Option<f64> {
        self.validate().ok()?;
        (self.total_pairs > 0).then(|| self.flipped_pairs as f64 / self.total_pairs as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn artifact_integrity_scorecard_separates_false_acceptance_and_mutation_detection() {
        let mut scorecard = ArtifactIntegrityScorecard::default();
        scorecard.record_case("raw-clean", true, true).unwrap();
        scorecard.record_case("raw-mutated-rejected", false, false).unwrap();
        scorecard.record_case("raw-mutated-accepted", false, true).unwrap();
        scorecard.record_case("raw-clean-rejected", true, false).unwrap();

        assert_eq!(scorecard.total, 4);
        assert_eq!(scorecard.true_clean, 1);
        assert_eq!(scorecard.false_clean, 1);
        assert_eq!(scorecard.false_reject, 1);
        assert_eq!(scorecard.true_reject, 1);
        assert_eq!(scorecard.clean_precision(), Some(0.5));
        assert_eq!(scorecard.clean_recall(), Some(0.5));
        assert_eq!(scorecard.false_acceptance_rate(), Some(0.5));
        assert_eq!(scorecard.mutation_detection_rate(), Some(0.5));
    }

    #[test]
    fn artifact_integrity_scorecard_rejects_duplicate_cases_and_bad_totals() {
        let mut scorecard = ArtifactIntegrityScorecard::default();
        scorecard.record_case("case-1", true, true).unwrap();
        assert_eq!(
            scorecard.record_case("case-1", false, false),
            Err(MetricError::DuplicatePairId)
        );

        let encoded = serde_json::json!({
            "total": 2,
            "true_clean": 1,
            "false_clean": 0,
            "false_reject": 0,
            "true_reject": 0,
            "observed_case_ids": ["case-1", "case-2"]
        });
        let decoded: ArtifactIntegrityScorecard = serde_json::from_value(encoded).unwrap();
        assert_eq!(
            decoded.validate(),
            Err(MetricError::ArtifactIntegrityCountMismatch)
        );
        assert_eq!(decoded.mutation_detection_rate(), None);
    }

    #[test]
    fn artifact_integrity_scorecard_rejects_blank_case_ids() {
        let mut scorecard = ArtifactIntegrityScorecard::default();
        assert_eq!(
            scorecard.record_case(" ", true, true),
            Err(MetricError::EmptyPairId)
        );
    }

    #[test]
    fn oracle_evidence_decomposition_separates_retrieval_from_interpretation() {
        let mut track = OracleEvidenceDecomposition::default();
        track
            .record_task(OracleEvidenceTask {
                task_id: "task-1".into(),
                gold_evidence_ids: BTreeSet::from(["source-a".into(), "source-b".into()]),
                retrieved_evidence_ids: BTreeSet::from(["source-a".into(), "source-x".into()]),
                expected_relation: ClaimRelationState::Supports,
                retrieved_relation: ClaimRelationState::Refutes,
                oracle_relation: ClaimRelationState::Supports,
            })
            .unwrap();
        track
            .record_task(OracleEvidenceTask {
                task_id: "task-2".into(),
                gold_evidence_ids: BTreeSet::from(["source-c".into()]),
                retrieved_evidence_ids: BTreeSet::from(["source-c".into()]),
                expected_relation: ClaimRelationState::Refutes,
                retrieved_relation: ClaimRelationState::Refutes,
                oracle_relation: ClaimRelationState::Refutes,
            })
            .unwrap();

        assert_eq!(track.evidence_precision(), Some(2.0 / 3.0));
        assert_eq!(track.evidence_recall(), Some(2.0 / 3.0));
        assert_eq!(track.retrieved_relation_accuracy(), Some(0.5));
        assert_eq!(track.oracle_relation_accuracy(), Some(1.0));
        assert_eq!(track.oracle_accuracy_gain(), Some(0.5));
    }

    #[test]
    fn oracle_evidence_decomposition_rejects_duplicates_and_bad_deserialized_tasks() {
        let mut track = OracleEvidenceDecomposition::default();
        let task = OracleEvidenceTask {
            task_id: "task-1".into(),
            gold_evidence_ids: BTreeSet::from(["source-a".into()]),
            retrieved_evidence_ids: BTreeSet::new(),
            expected_relation: ClaimRelationState::Supports,
            retrieved_relation: ClaimRelationState::Unclassified,
            oracle_relation: ClaimRelationState::Supports,
        };
        track.record_task(task.clone()).unwrap();
        assert_eq!(track.record_task(task), Err(MetricError::DuplicatePairId));

        let encoded = serde_json::json!({
            "tasks": {
                "task-2": {
                    "task_id": "task-2",
                    "gold_evidence_ids": [],
                    "retrieved_evidence_ids": [],
                    "expected_relation": "SUPPORTS",
                    "retrieved_relation": "UNCLASSIFIED",
                    "oracle_relation": "SUPPORTS"
                }
            }
        });
        let decoded: OracleEvidenceDecomposition = serde_json::from_value(encoded).unwrap();
        assert_eq!(
            decoded.validate(),
            Err(MetricError::InvalidOracleEvidenceTask)
        );
        assert_eq!(decoded.evidence_precision(), None);
        assert_eq!(decoded.oracle_relation_accuracy(), None);
    }

    #[test]
    fn cost_efficiency_requires_noninferior_quality_and_twenty_five_percent_saving() {
        let task_ids: BTreeSet<String> = (0..100).map(|index| format!("task-{index:03}")).collect();
        let comparison = CostEfficiencyComparison {
            matched_task_count: 100,
            baseline_task_ids: task_ids.clone(),
            candidate_task_ids: task_ids,
            baseline_budget_profile_sha256: "b".repeat(64),
            candidate_budget_profile_sha256: "b".repeat(64),
            baseline_verified_correct_task_ids: (0..50)
                .map(|index| format!("task-{index:03}"))
                .collect(),
            candidate_verified_correct_task_ids: (0..50)
                .map(|index| format!("task-{index:03}"))
                .collect(),
            baseline_total_cost_microusd: 100_000_000,
            candidate_total_cost_microusd: 75_000_000,
            baseline_verified_correct: 50,
            candidate_verified_correct: 50,
        };
        assert_eq!(
            comparison.baseline_cost_per_verified_correct(),
            Some(2_000_000.0)
        );
        assert_eq!(
            comparison.candidate_cost_per_verified_correct(),
            Some(1_500_000.0)
        );
        assert_eq!(comparison.savings_fraction(), Some(0.25));
        assert!(comparison.qualifies_for_25pct_saving());
    }

    #[test]
    fn cost_efficiency_rejects_different_task_ids_even_when_counts_match() {
        let baseline_task_ids = BTreeSet::from(["task-a".into(), "task-b".into()]);
        let candidate_task_ids = BTreeSet::from(["task-a".into(), "task-c".into()]);
        let comparison = CostEfficiencyComparison {
            matched_task_count: 2,
            baseline_task_ids,
            candidate_task_ids,
            baseline_budget_profile_sha256: "b".repeat(64),
            candidate_budget_profile_sha256: "b".repeat(64),
            baseline_verified_correct_task_ids: BTreeSet::from(["task-a".into(), "task-b".into()]),
            candidate_verified_correct_task_ids: BTreeSet::from(["task-a".into(), "task-c".into()]),
            baseline_total_cost_microusd: 100,
            candidate_total_cost_microusd: 50,
            baseline_verified_correct: 2,
            candidate_verified_correct: 2,
        };
        assert_eq!(
            comparison.validate(),
            Err(MetricError::InvalidCostComparison)
        );
        assert!(!comparison.qualifies_for_25pct_saving());
    }

    #[test]
    fn equal_correct_counts_with_different_paired_outcomes_fail_noninferiority() {
        let task_ids = BTreeSet::from(["task-a".into(), "task-b".into(), "task-c".into()]);
        let comparison = CostEfficiencyComparison {
            matched_task_count: 3,
            baseline_task_ids: task_ids.clone(),
            candidate_task_ids: task_ids,
            baseline_budget_profile_sha256: "b".repeat(64),
            candidate_budget_profile_sha256: "b".repeat(64),
            baseline_verified_correct_task_ids: BTreeSet::from(["task-a".into(), "task-b".into()]),
            candidate_verified_correct_task_ids: BTreeSet::from(["task-a".into(), "task-c".into()]),
            baseline_total_cost_microusd: 300,
            candidate_total_cost_microusd: 100,
            baseline_verified_correct: 2,
            candidate_verified_correct: 2,
        };
        assert_eq!(comparison.validate(), Ok(()));
        assert!((comparison.savings_fraction().unwrap() - 2.0 / 3.0).abs() < 1e-12);
        assert!(!comparison.candidate_quality_noninferior());
        assert!(!comparison.qualifies_for_25pct_saving());
    }

    #[test]
    fn lower_quality_candidate_cannot_pass_efficiency_gate_even_when_cheaper() {
        let task_ids: BTreeSet<String> = (0..100).map(|index| format!("task-{index:03}")).collect();
        let comparison = CostEfficiencyComparison {
            matched_task_count: 100,
            baseline_task_ids: task_ids.clone(),
            candidate_task_ids: task_ids,
            baseline_budget_profile_sha256: "b".repeat(64),
            candidate_budget_profile_sha256: "b".repeat(64),
            baseline_verified_correct_task_ids: (0..50)
                .map(|index| format!("task-{index:03}"))
                .collect(),
            candidate_verified_correct_task_ids: (0..49)
                .map(|index| format!("task-{index:03}"))
                .collect(),
            baseline_total_cost_microusd: 100_000_000,
            candidate_total_cost_microusd: 50_000_000,
            baseline_verified_correct: 50,
            candidate_verified_correct: 49,
        };
        assert!(comparison.savings_fraction().unwrap() > 0.25);
        assert!(!comparison.candidate_quality_noninferior());
        assert!(!comparison.qualifies_for_25pct_saving());
    }

    #[test]
    fn cost_efficiency_rejects_different_resource_budgets() {
        let task_ids = BTreeSet::from(["task-a".into(), "task-b".into()]);
        let comparison = CostEfficiencyComparison {
            matched_task_count: 2,
            baseline_task_ids: task_ids.clone(),
            candidate_task_ids: task_ids,
            baseline_budget_profile_sha256: "a".repeat(64),
            candidate_budget_profile_sha256: "b".repeat(64),
            baseline_verified_correct_task_ids: BTreeSet::from(["task-a".into()]),
            candidate_verified_correct_task_ids: BTreeSet::from(["task-a".into()]),
            baseline_total_cost_microusd: 100,
            candidate_total_cost_microusd: 50,
            baseline_verified_correct: 1,
            candidate_verified_correct: 1,
        };
        assert_eq!(
            comparison.validate(),
            Err(MetricError::InvalidCostComparison)
        );
        assert!(!comparison.qualifies_for_25pct_saving());
    }

    #[test]
    fn cost_efficiency_rejects_unmatched_or_unmeasurable_comparisons() {
        let comparison = CostEfficiencyComparison {
            matched_task_count: 0,
            baseline_task_ids: BTreeSet::new(),
            candidate_task_ids: BTreeSet::new(),
            baseline_budget_profile_sha256: "b".repeat(64),
            candidate_budget_profile_sha256: "b".repeat(64),
            baseline_verified_correct_task_ids: BTreeSet::from(["task-1".into()]),
            candidate_verified_correct_task_ids: BTreeSet::from(["task-1".into()]),
            baseline_total_cost_microusd: 100,
            candidate_total_cost_microusd: 50,
            baseline_verified_correct: 1,
            candidate_verified_correct: 1,
        };
        assert_eq!(
            comparison.validate(),
            Err(MetricError::InvalidCostComparison)
        );
        assert!(!comparison.qualifies_for_25pct_saving());
    }

    #[test]
    fn lineage_scorecard_keeps_unknown_separate_from_known_dependence() {
        let mut scorecard = LineageIndependenceScorecard::default();
        scorecard
            .record_case("same-origin", GoldLineageStatus::KnownDependent, false)
            .unwrap();
        scorecard
            .record_case("shared-dataset", GoldLineageStatus::KnownDependent, true)
            .unwrap();
        scorecard
            .record_case("verified-independent", GoldLineageStatus::Independent, true)
            .unwrap();
        scorecard
            .record_case(
                "unknown-lineage-abstained",
                GoldLineageStatus::Unknown,
                false,
            )
            .unwrap();
        scorecard
            .record_case("unknown-lineage-promoted", GoldLineageStatus::Unknown, true)
            .unwrap();
        scorecard
            .record_case("missed-independent", GoldLineageStatus::Independent, false)
            .unwrap();

        assert_eq!(scorecard.total, 6);
        assert_eq!(scorecard.true_positive, 1);
        assert_eq!(scorecard.false_positive, 1);
        assert_eq!(scorecard.false_negative, 1);
        assert_eq!(scorecard.true_negative, 1);
        assert_eq!(scorecard.unknown_total, 2);
        assert_eq!(scorecard.unknown_claimed_independent, 1);
        assert_eq!(scorecard.precision(), Some(0.5));
        assert_eq!(scorecard.recall(), Some(0.5));
        assert_eq!(scorecard.false_independence_rate(), Some(0.5));
        assert_eq!(scorecard.unknown_promotion_rate(), Some(0.5));
    }

    #[test]
    fn lineage_scorecard_rejects_duplicate_case_ids_and_bad_serialized_counts() {
        let mut scorecard = LineageIndependenceScorecard::default();
        scorecard
            .record_case("case-1", GoldLineageStatus::KnownDependent, false)
            .unwrap();
        assert_eq!(
            scorecard.record_case("case-1", GoldLineageStatus::Independent, true),
            Err(MetricError::DuplicatePairId)
        );

        let encoded = serde_json::json!({
            "total": 2,
            "true_positive": 1,
            "false_positive": 0,
            "false_negative": 0,
            "true_negative": 0,
            "unknown_total": 0,
            "unknown_claimed_independent": 0,
            "observed_case_ids": ["case-1", "case-2"]
        });
        let decoded: LineageIndependenceScorecard = serde_json::from_value(encoded).unwrap();
        assert_eq!(decoded.validate(), Err(MetricError::LineageCountMismatch));
    }

    #[test]
    fn correction_impact_scores_exact_invalidation_and_preservation() {
        let expected = ExpectedImpact {
            must_invalidate: BTreeSet::from(["claim-a".into(), "claim-b".into()]),
            must_preserve: BTreeSet::from(["claim-c".into(), "artifact-d".into()]),
        };
        let observed = BTreeSet::from(["claim-a".into(), "claim-b".into()]);
        let score = score_correction_impact(&expected, &observed).unwrap();

        assert_eq!(score.true_positive_invalidations, 2);
        assert_eq!(score.false_positive_invalidations, 0);
        assert_eq!(score.false_negative_invalidations, 0);
        assert_eq!(score.precision, Some(1.0));
        assert_eq!(score.recall, Some(1.0));
        assert_eq!(score.preservation_rate, Some(1.0));
        assert!(score.exact);
    }

    #[test]
    fn correction_impact_penalizes_missing_and_over_invalidation() {
        let expected = ExpectedImpact {
            must_invalidate: BTreeSet::from(["claim-a".into(), "claim-b".into()]),
            must_preserve: BTreeSet::from(["claim-c".into()]),
        };
        let observed = BTreeSet::from(["claim-a".into(), "claim-c".into(), "unexpected-x".into()]);
        let score = score_correction_impact(&expected, &observed).unwrap();

        assert_eq!(score.true_positive_invalidations, 1);
        assert_eq!(score.false_positive_invalidations, 2);
        assert_eq!(score.false_negative_invalidations, 1);
        assert_eq!(score.precision, Some(1.0 / 3.0));
        assert_eq!(score.recall, Some(0.5));
        assert_eq!(score.preservation_rate, Some(0.0));
        assert_eq!(
            score.preservation_violations,
            BTreeSet::from(["claim-c".into()])
        );
        assert!(!score.exact);
    }

    #[test]
    fn correction_impact_rejects_blank_object_ids() {
        let expected = ExpectedImpact {
            must_invalidate: BTreeSet::from(["".into()]),
            must_preserve: BTreeSet::from(["claim-a".into()]),
        };
        let observed = BTreeSet::from(["claim-a".into()]);
        assert_eq!(
            score_correction_impact(&expected, &observed),
            Err(MetricError::InvalidImpactContract)
        );
    }

    #[test]
    fn correction_impact_rejects_conflicting_expected_sets() {
        let expected = ExpectedImpact {
            must_invalidate: BTreeSet::from(["claim-a".into()]),
            must_preserve: BTreeSet::from(["claim-a".into()]),
        };
        assert_eq!(
            score_correction_impact(&expected, &BTreeSet::new()),
            Err(MetricError::ConflictingImpactContract)
        );
    }

    #[test]
    fn confusion_matrix_exposes_false_support_and_unclassified_promotions() {
        let mut matrix = RelationConfusionMatrix::default();
        matrix
            .record(ClaimRelationState::Supports, ClaimRelationState::Supports)
            .unwrap();
        matrix
            .record(ClaimRelationState::Refutes, ClaimRelationState::Supports)
            .unwrap();
        matrix
            .record(
                ClaimRelationState::Unclassified,
                ClaimRelationState::Irrelevant,
            )
            .unwrap();
        matrix
            .record(ClaimRelationState::Qualifies, ClaimRelationState::Qualifies)
            .unwrap();

        assert_eq!(matrix.total, 4);
        assert_eq!(matrix.false_support_promotions().unwrap(), 1);
        assert_eq!(matrix.unsupported_promotions().unwrap(), 1);
        assert_eq!(
            matrix
                .class_score(ClaimRelationState::Supports)
                .unwrap()
                .precision,
            Some(0.5)
        );
        assert_eq!(
            matrix
                .class_score(ClaimRelationState::Supports)
                .unwrap()
                .recall,
            Some(1.0)
        );
        assert!(matrix.macro_f1().is_some());
    }

    #[test]
    fn selective_risk_is_reported_with_coverage() {
        let mut matrix = RelationConfusionMatrix::default();
        matrix
            .record(ClaimRelationState::Supports, ClaimRelationState::Supports)
            .unwrap();
        matrix
            .record(
                ClaimRelationState::Refutes,
                ClaimRelationState::Unclassified,
            )
            .unwrap();
        matrix
            .record(
                ClaimRelationState::Qualifies,
                ClaimRelationState::Irrelevant,
            )
            .unwrap();

        assert_eq!(matrix.coverage(), Some(2.0 / 3.0));
        assert_eq!(matrix.selective_risk(), Some(0.5));
        assert_eq!(RelationConfusionMatrix::default().coverage(), None);
        assert_eq!(RelationConfusionMatrix::default().selective_risk(), None);
    }

    #[test]
    fn scorecard_serializes_and_round_trips_stably() {
        let mut matrix = RelationConfusionMatrix::default();
        matrix
            .record(ClaimRelationState::Supports, ClaimRelationState::Supports)
            .unwrap();
        matrix
            .record(
                ClaimRelationState::Unclassified,
                ClaimRelationState::Unclassified,
            )
            .unwrap();

        let encoded = serde_json::to_string(&matrix).unwrap();
        let decoded: RelationConfusionMatrix = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, matrix);
        assert!(encoded.contains("SUPPORTS"));
        assert!(encoded.contains("UNCLASSIFIED"));
    }

    #[test]
    fn confusion_matrix_counter_overflow_is_rejected_without_partial_mutation() {
        let mut matrix = RelationConfusionMatrix {
            counts: BTreeMap::from([(
                ClaimRelationState::Supports,
                BTreeMap::from([(ClaimRelationState::Supports, u64::MAX)]),
            )]),
            total: u64::MAX,
        };
        let before = matrix.clone();
        assert_eq!(
            matrix.record(ClaimRelationState::Supports, ClaimRelationState::Supports),
            Err(MetricError::CounterOverflow)
        );
        assert_eq!(matrix, before);
    }

    #[test]
    fn deserialized_confusion_matrix_rejects_inconsistent_totals() {
        let encoded = serde_json::json!({
            "counts": {"SUPPORTS": {"SUPPORTS": 2}},
            "total": 1
        });
        let matrix: RelationConfusionMatrix = serde_json::from_value(encoded).unwrap();
        assert_eq!(matrix.validate(), Err(MetricError::CountTotalMismatch));
        assert_eq!(
            matrix.class_score(ClaimRelationState::Supports),
            Err(MetricError::CountTotalMismatch)
        );
        assert_eq!(
            matrix.false_support_promotions(),
            Err(MetricError::CountTotalMismatch)
        );
        assert_eq!(
            matrix.unsupported_promotions(),
            Err(MetricError::CountTotalMismatch)
        );
        assert_eq!(matrix.macro_f1(), None);
    }

    #[test]
    fn deserialized_perturbation_audit_rejects_inconsistent_counters() {
        let encoded = serde_json::json!({
            "total_pairs": 2,
            "flipped_pairs": 3,
            "flipped_to_supports": 2,
            "flipped_to_refutes": 1,
            "observed_pair_ids": ["pair-1", "pair-2"]
        });
        let audit: PerturbationRobustness = serde_json::from_value(encoded).unwrap();
        assert_eq!(
            audit.validate(),
            Err(MetricError::PerturbationCountMismatch)
        );
    }

    #[test]
    fn evidence_order_flip_accounting_is_deterministic_and_deduplicated() {
        let mut audit = PerturbationRobustness::default();
        audit
            .record_pair(
                "pair-1",
                ClaimRelationState::Supports,
                ClaimRelationState::Supports,
            )
            .unwrap();
        audit
            .record_pair(
                "pair-2",
                ClaimRelationState::Refutes,
                ClaimRelationState::Supports,
            )
            .unwrap();
        audit
            .record_pair(
                "pair-3",
                ClaimRelationState::Unclassified,
                ClaimRelationState::Refutes,
            )
            .unwrap();

        assert_eq!(audit.total_pairs, 3);
        assert_eq!(audit.flipped_pairs, 2);
        assert_eq!(audit.flipped_to_supports, 1);
        assert_eq!(audit.flipped_to_refutes, 1);
        assert_eq!(audit.flip_rate(), Some(2.0 / 3.0));
        assert_eq!(
            audit.record_pair(
                "pair-1",
                ClaimRelationState::Supports,
                ClaimRelationState::Refutes
            ),
            Err(MetricError::DuplicatePairId)
        );
        assert_eq!(
            audit.record_pair(
                "   ",
                ClaimRelationState::Supports,
                ClaimRelationState::Supports
            ),
            Err(MetricError::EmptyPairId)
        );
    }
}
