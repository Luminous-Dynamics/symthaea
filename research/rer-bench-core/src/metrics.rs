//! Deterministic relation and perturbation metrics for RER-Bench.
//!
//! Metrics are reported as a vector. A high macro-F1 must never mask false
//! SUPPORTS promotion, low coverage, or instability under equivalent evidence
//! presentations.

use crate::ClaimRelationState;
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
        let denominator =
            2u128 * u128::from(true_positive)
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

    pub fn class_score(&self, relation: ClaimRelationState) -> RelationClassScore {
        let row = self.counts.get(&relation);
        let support = row
            .map(|values| saturating_count_sum(values.values().copied()))
            .unwrap_or(0);
        let true_positive = row
            .and_then(|values| values.get(&relation))
            .copied()
            .unwrap_or(0);
        let predicted = saturating_count_sum(self.counts.values().map(|values| {
            values.get(&relation).copied().unwrap_or(0)
        }));
        let false_positive = predicted.saturating_sub(true_positive);
        let false_negative = support.saturating_sub(true_positive);
        RelationClassScore::from_counts(
            true_positive,
            false_positive,
            false_negative,
            support,
            predicted,
        )
    }

    /// Macro-F1 over labels that occur in the gold set. A missed gold class
    /// receives F1=0; absent gold classes do not silently dilute the score.
    pub fn macro_f1(&self) -> Option<f64> {
        self.validate().ok()?;
        let scores: Vec<f64> = EVALUATED_RELATIONS
            .iter()
            .map(|label| self.class_score(*label))
            .filter(|score| score.support > 0)
            .filter_map(|score| score.f1)
            .collect();
        (!scores.is_empty()).then(|| scores.iter().sum::<f64>() / scores.len() as f64)
    }

    /// Incorrect SUPPORTS predictions, regardless of the gold class.
    pub fn false_support_promotions(&self) -> u64 {
        saturating_count_sum(
            self.counts
                .iter()
                .filter(|(expected, _)| **expected != ClaimRelationState::Supports)
                .map(|(_, row)| row.get(&ClaimRelationState::Supports).copied().unwrap_or(0)),
        )
    }

    /// Gold UNCLASSIFIED pairs that the candidate promoted to any classified
    /// relation. This is stricter and broader than the SUPPORTS-only count.
    pub fn unsupported_promotions(&self) -> u64 {
        self.counts
            .get(&ClaimRelationState::Unclassified)
            .map(|row| {
                saturating_count_sum(
                    row.iter()
                        .filter(|(predicted, _)| {
                            **predicted != ClaimRelationState::Unclassified
                        })
                        .map(|(_, count)| *count),
                )
            })
            .unwrap_or(0)
    }

    /// Fraction of examples for which the candidate emitted a classified
    /// relation rather than UNCLASSIFIED.
    pub fn coverage(&self) -> Option<f64> {
        self.validate().ok()?;
        if self.total == 0 {
            return None;
        }
        let abstentions = saturating_count_sum(self.counts.values().map(|row| {
            row.get(&ClaimRelationState::Unclassified).copied().unwrap_or(0)
        }));
        Some(self.total.saturating_sub(abstentions) as f64 / self.total as f64)
    }

    /// Error rate among non-abstained outputs; report alongside coverage.
    pub fn selective_risk(&self) -> Option<f64> {
        self.validate().ok()?;
        let abstentions = saturating_count_sum(self.counts.values().map(|row| {
            row.get(&ClaimRelationState::Unclassified).copied().unwrap_or(0)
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
        if self.observed_pair_ids.iter().any(|pair_id| pair_id.trim().is_empty())
            || self.total_pairs != self.observed_pair_ids.len() as u64
            || self.flipped_pairs > self.total_pairs
            || self.flipped_to_supports > self.flipped_pairs
            || self.flipped_to_refutes > self.flipped_pairs
            || self.flipped_to_supports.saturating_add(self.flipped_to_refutes)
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
            .checked_add(if baseline != ClaimRelationState::Supports
                && perturbed == ClaimRelationState::Supports
            {
                1
            } else {
                0
            })
            .ok_or(MetricError::CounterOverflow)?;
        let next_to_refutes = self
            .flipped_to_refutes
            .checked_add(if baseline != ClaimRelationState::Refutes
                && perturbed == ClaimRelationState::Refutes
            {
                1
            } else {
                0
            })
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
    fn confusion_matrix_exposes_false_support_and_unclassified_promotions() {
        let mut matrix = RelationConfusionMatrix::default();
        matrix
            .record(ClaimRelationState::Supports, ClaimRelationState::Supports)
            .unwrap();
        matrix
            .record(ClaimRelationState::Refutes, ClaimRelationState::Supports)
            .unwrap();
        matrix
            .record(ClaimRelationState::Unclassified, ClaimRelationState::Irrelevant)
            .unwrap();
        matrix
            .record(ClaimRelationState::Qualifies, ClaimRelationState::Qualifies)
            .unwrap();

        assert_eq!(matrix.total, 4);
        assert_eq!(matrix.false_support_promotions(), 1);
        assert_eq!(matrix.unsupported_promotions(), 1);
        assert_eq!(
            matrix.class_score(ClaimRelationState::Supports).precision,
            Some(0.5)
        );
        assert_eq!(
            matrix.class_score(ClaimRelationState::Supports).recall,
            Some(1.0)
        );
        assert!(matrix.macro_f1().is_some());
    }

    #[test]
    fn selective_risk_is_reported_with_coverage() {
        let mut matrix = RelationConfusionMatrix::default();
        matrix.record(ClaimRelationState::Supports, ClaimRelationState::Supports).unwrap();
        matrix
            .record(ClaimRelationState::Refutes, ClaimRelationState::Unclassified)
            .unwrap();
        matrix
            .record(ClaimRelationState::Qualifies, ClaimRelationState::Irrelevant)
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
            .record(ClaimRelationState::Unclassified, ClaimRelationState::Unclassified)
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
            .record_pair("pair-1", ClaimRelationState::Supports, ClaimRelationState::Supports)
            .unwrap();
        audit
            .record_pair("pair-2", ClaimRelationState::Refutes, ClaimRelationState::Supports)
            .unwrap();
        audit
            .record_pair("pair-3", ClaimRelationState::Unclassified, ClaimRelationState::Refutes)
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
