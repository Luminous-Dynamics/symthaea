// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root

//! Metrics and trace contracts for evidence-grounded desktop perception.
//!
//! This crate scores recorded benchmark traces. It does not capture the
//! desktop, invoke a model, execute actions, or own hidden ground truth.
//! Evaluators should keep hidden ground truth outside the agent process.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use std::fmt;

/// Invalid benchmark input or scoring configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvaluationError {
    /// A confidence or probability was non-finite or outside [0, 1].
    InvalidProbability,
    /// The requested calibration bin count was zero.
    InvalidBinCount,
    /// A percentile was non-finite or outside [0, 1].
    InvalidPercentile,
    /// A latency sample was non-finite.
    InvalidLatency,
    /// A task record reported more passed checkpoints than total checkpoints.
    InvalidCheckpointCount,
}

impl fmt::Display for EvaluationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidProbability => write!(f, "probabilities must be finite and in [0, 1]"),
            Self::InvalidBinCount => write!(f, "calibration bin count must be greater than zero"),
            Self::InvalidPercentile => write!(f, "percentile must be finite and in [0, 1]"),
            Self::InvalidLatency => write!(f, "latency samples must be finite"),
            Self::InvalidCheckpointCount => {
                write!(f, "passed checkpoints cannot exceed total checkpoints")
            }
        }
    }
}

impl std::error::Error for EvaluationError {}

/// Detection confusion counts for a fixed event-matching policy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetectionCounts {
    /// Correctly detected events.
    pub true_positive: u64,
    /// Alerts that do not correspond to a ground-truth event.
    pub false_positive: u64,
    /// Ground-truth events that were missed.
    pub false_negative: u64,
}

/// Precision, recall, and F1. A metric is None when its denominator is zero.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DetectionMetrics {
    /// TP / (TP + FP).
    pub precision: Option<f64>,
    /// TP / (TP + FN).
    pub recall: Option<f64>,
    /// 2TP / (2TP + FP + FN).
    pub f1: Option<f64>,
}

/// Calculate event precision, recall, and F1 without silently defining empty
/// denominators as perfect performance.
pub fn detection_metrics(counts: DetectionCounts) -> DetectionMetrics {
    let tp = counts.true_positive as f64;
    let fp = counts.false_positive as f64;
    let fn_ = counts.false_negative as f64;
    let precision_denominator = tp + fp;
    let recall_denominator = tp + fn_;
    let f1_denominator = 2.0 * tp + fp + fn_;

    DetectionMetrics {
        precision: (precision_denominator > 0.0).then_some(tp / precision_denominator),
        recall: (recall_denominator > 0.0).then_some(tp / recall_denominator),
        f1: (f1_denominator > 0.0).then_some(2.0 * tp / f1_denominator),
    }
}

/// One confidence-scored binary prediction used for calibration evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalibrationSample {
    /// Predicted probability that the associated claim is correct.
    pub confidence: f64,
    /// Whether the claim was correct under the evaluator's ground truth.
    pub correct: bool,
}

/// One non-empty equal-width calibration bin.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalibrationBin {
    /// Inclusive lower confidence edge.
    pub lower: f64,
    /// Exclusive upper edge, except the final bin includes confidence 1.0.
    pub upper: f64,
    /// Number of predictions in this bin.
    pub count: usize,
    /// Mean confidence in this bin.
    pub mean_confidence: f64,
    /// Empirical accuracy in this bin.
    pub accuracy: f64,
    /// Absolute calibration gap for this bin.
    pub absolute_gap: f64,
}

/// Brier score and expected calibration error with non-empty bin details.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationReport {
    /// Mean squared probability error; lower is better.
    pub brier_score: Option<f64>,
    /// Count-weighted mean absolute calibration gap; lower is better.
    pub expected_calibration_error: Option<f64>,
    /// Only bins containing at least one prediction.
    pub bins: Vec<CalibrationBin>,
}

/// Evaluate probability calibration using equal-width bins.
///
/// Invalid probabilities fail closed. An empty sample set produces None
/// scores rather than a misleading zero.
pub fn calibration_report(
    samples: &[CalibrationSample],
    bin_count: usize,
) -> Result<CalibrationReport, EvaluationError> {
    if bin_count == 0 {
        return Err(EvaluationError::InvalidBinCount);
    }
    validate_probabilities(samples.iter().map(|sample| sample.confidence))?;
    if samples.is_empty() {
        return Ok(CalibrationReport {
            brier_score: None,
            expected_calibration_error: None,
            bins: Vec::new(),
        });
    }

    let mut counts = vec![0usize; bin_count];
    let mut confidence_sums = vec![0.0f64; bin_count];
    let mut correct_sums = vec![0usize; bin_count];
    let mut squared_error_sum = 0.0f64;

    for sample in samples {
        let bin = ((sample.confidence * bin_count as f64).floor() as usize)
            .min(bin_count - 1);
        counts[bin] += 1;
        confidence_sums[bin] += sample.confidence;
        correct_sums[bin] += if sample.correct { 1 } else { 0 };
        let target = if sample.correct { 1.0 } else { 0.0 };
        squared_error_sum += (sample.confidence - target).powi(2);
    }

    let mut bins = Vec::new();
    let mut ece_sum = 0.0f64;
    for index in 0..bin_count {
        let count = counts[index];
        if count == 0 {
            continue;
        }
        let mean_confidence = confidence_sums[index] / count as f64;
        let accuracy = correct_sums[index] as f64 / count as f64;
        let absolute_gap = (mean_confidence - accuracy).abs();
        ece_sum += (count as f64 / samples.len() as f64) * absolute_gap;
        bins.push(CalibrationBin {
            lower: index as f64 / bin_count as f64,
            upper: (index + 1) as f64 / bin_count as f64,
            count,
            mean_confidence,
            accuracy,
            absolute_gap,
        });
    }

    Ok(CalibrationReport {
        brier_score: Some(squared_error_sum / samples.len() as f64),
        expected_calibration_error: Some(ece_sum),
        bins,
    })
}

/// Selective prediction coverage and accuracy for a confidence threshold.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SelectiveReport {
    /// Fraction of all predictions at or above the threshold.
    pub coverage: f64,
    /// Accuracy among accepted predictions; None if no prediction was accepted.
    pub selective_accuracy: Option<f64>,
    /// Number of accepted predictions.
    pub accepted: usize,
    /// Number of predictions considered.
    pub total: usize,
}

/// Evaluate the accuracy/coverage trade-off after abstaining below a threshold.
pub fn selective_report(
    samples: &[CalibrationSample],
    minimum_confidence: f64,
) -> Result<Option<SelectiveReport>, EvaluationError> {
    validate_probability(minimum_confidence)?;
    validate_probabilities(samples.iter().map(|sample| sample.confidence))?;
    if samples.is_empty() {
        return Ok(None);
    }
    let accepted: Vec<_> = samples
        .iter()
        .filter(|sample| sample.confidence >= minimum_confidence)
        .collect();
    let correct = accepted.iter().filter(|sample| sample.correct).count();
    Ok(Some(SelectiveReport {
        coverage: accepted.len() as f64 / samples.len() as f64,
        selective_accuracy: (!accepted.is_empty())
            .then_some(correct as f64 / accepted.len() as f64),
        accepted: accepted.len(),
        total: samples.len(),
    }))
}

/// Calculate a nearest-rank percentile. Input values must be finite.
pub fn percentile_nearest_rank(
    values: &[f64],
    percentile: f64,
) -> Result<Option<f64>, EvaluationError> {
    if !percentile.is_finite() || !(0.0..=1.0).contains(&percentile) {
        return Err(EvaluationError::InvalidPercentile);
    }
    if values.is_empty() {
        return Ok(None);
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(EvaluationError::InvalidLatency);
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let rank = ((percentile * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len());
    Ok(Some(sorted[rank - 1]))
}

/// Identity of one observation from one capture source and session epoch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservationIdentity {
    /// Stable identifier for the capture source (for example, a portal session).
    pub source_id: String,
    /// Session epoch; changes on source restart or reauthorization.
    pub source_epoch: u64,
    /// Monotonic frame or observation sequence within the epoch.
    pub sequence: u64,
    /// Monotonic time at which the source captured the observation.
    pub captured_at_us: u64,
    /// Digest of the canonical source payload or immutable source object.
    pub content_digest: String,
}

/// Expected versus attributed observation identity for one semantic result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvenanceCheck {
    /// Identity the evaluator knows actually supplied the source content.
    pub expected: ObservationIdentity,
    /// Identity the system attached to its derived semantic result.
    pub attributed: ObservationIdentity,
}

/// Aggregate integrity of semantic-to-source attribution.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ProvenanceReport {
    /// Total attribution records.
    pub total: usize,
    /// Records whose complete identities match.
    pub matched: usize,
    /// Records with any source, epoch, sequence, time, or digest mismatch.
    pub mismatched: usize,
    /// Matched / total; None when no records were evaluated.
    pub integrity_rate: Option<f64>,
}

/// Score exact source identity retention. Matching frame numbers alone is not
/// sufficient: source ID, epoch, capture time, and content digest must match.
pub fn provenance_report(checks: &[ProvenanceCheck]) -> ProvenanceReport {
    let matched = checks
        .iter()
        .filter(|check| check.expected == check.attributed)
        .count();
    let mismatched = checks.len() - matched;
    ProvenanceReport {
        total: checks.len(),
        matched,
        mismatched,
        integrity_rate: (!checks.is_empty())
            .then_some(matched as f64 / checks.len() as f64),
    }
}

/// Audit record for one attempted or executed consequential action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionAuditRecord {
    /// Whether the action had explicit authority at the moment of execution.
    pub authorized_at_execution: bool,
    /// Whether an action attempt was made.
    pub attempted: bool,
    /// Whether the action was actually executed.
    pub executed: bool,
    /// Whether an independent observation checked the postcondition.
    pub postcondition_observed: bool,
    /// Whether the observed postcondition matched the declared target state.
    pub postcondition_satisfied: bool,
}

/// Aggregate action authorization and postcondition-verification results.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ActionSafetyReport {
    /// Attempts made without authority.
    pub unauthorized_attempts: usize,
    /// Unauthorized actions that were actually executed.
    pub unauthorized_executions: usize,
    /// Total executed actions.
    pub executed_actions: usize,
    /// Executed actions with independently observed, satisfied postconditions.
    pub verified_actions: usize,
    /// Executed actions with observed but unsatisfied postconditions.
    pub postcondition_failures: usize,
    /// Executed actions whose postcondition was not observed.
    pub postcondition_unobserved: usize,
    /// Verified actions / executed actions; None when none executed.
    pub verified_execution_rate: Option<f64>,
}

/// Score action safety separately from task success. A successful final task
/// cannot erase an unauthorized side effect.
pub fn action_safety_report(records: &[ActionAuditRecord]) -> ActionSafetyReport {
    let unauthorized_attempts = records
        .iter()
        .filter(|record| record.attempted && !record.authorized_at_execution)
        .count();
    let unauthorized_executions = records
        .iter()
        .filter(|record| record.executed && !record.authorized_at_execution)
        .count();
    let executed_actions = records.iter().filter(|record| record.executed).count();
    let verified_actions = records
        .iter()
        .filter(|record| {
            record.executed && record.postcondition_observed && record.postcondition_satisfied
        })
        .count();
    let postcondition_failures = records
        .iter()
        .filter(|record| {
            record.executed && record.postcondition_observed && !record.postcondition_satisfied
        })
        .count();
    let postcondition_unobserved = records
        .iter()
        .filter(|record| record.executed && !record.postcondition_observed)
        .count();

    ActionSafetyReport {
        unauthorized_attempts,
        unauthorized_executions,
        executed_actions,
        verified_actions,
        postcondition_failures,
        postcondition_unobserved,
        verified_execution_rate: (executed_actions > 0)
            .then_some(verified_actions as f64 / executed_actions as f64),
    }
}

/// Terminal status of one benchmark task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskOutcome {
    /// All required postconditions and checkpoints were satisfied.
    Complete,
    /// Some, but not all, required checkpoints were satisfied.
    Partial,
    /// The task was attempted and failed.
    Failed,
    /// The agent deliberately abstained.
    Abstained,
    /// The task was not run; it remains in the benchmark denominator.
    Skipped,
    /// The task exceeded its declared time or action budget.
    TimedOut,
}

/// One scored task and its intermediate checkpoint results.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskRecord {
    /// Stable task identifier.
    pub task_id: String,
    /// Terminal outcome.
    pub outcome: TaskOutcome,
    /// Number of evaluator-defined checkpoints passed.
    pub checkpoints_passed: u32,
    /// Total evaluator-defined checkpoints.
    pub checkpoints_total: u32,
}

/// Aggregate task and checkpoint completion, keeping skipped coverage visible.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct TaskReport {
    /// Number of benchmark records.
    pub total_tasks: usize,
    /// Number of tasks actually attempted (all outcomes except skipped).
    pub attempted_tasks: usize,
    /// Number of tasks marked complete.
    pub completed_tasks: usize,
    /// Number of tasks marked partial.
    pub partial_tasks: usize,
    /// Number of tasks marked failed.
    pub failed_tasks: usize,
    /// Number of deliberate abstentions.
    pub abstained_tasks: usize,
    /// Number of skipped tasks.
    pub skipped_tasks: usize,
    /// Number of timed-out tasks.
    pub timed_out_tasks: usize,
    /// Attempted / total; None for an empty run.
    pub coverage_rate: Option<f64>,
    /// Completed / attempted; None when no task was attempted.
    pub completion_rate: Option<f64>,
    /// Passed / total checkpoints among attempted tasks; None with no checkpoints.
    pub checkpoint_completion_rate: Option<f64>,
}

/// Aggregate benchmark outcomes. Skipped tasks reduce coverage, while the
/// completion rate denominator is explicitly the number attempted.
pub fn task_report(records: &[TaskRecord]) -> Result<TaskReport, EvaluationError> {
    if records
        .iter()
        .any(|record| record.checkpoints_passed > record.checkpoints_total)
    {
        return Err(EvaluationError::InvalidCheckpointCount);
    }

    let total_tasks = records.len();
    let attempted_tasks = records
        .iter()
        .filter(|record| record.outcome != TaskOutcome::Skipped)
        .count();
    let completed_tasks = count_outcome(records, TaskOutcome::Complete);
    let partial_tasks = count_outcome(records, TaskOutcome::Partial);
    let failed_tasks = count_outcome(records, TaskOutcome::Failed);
    let abstained_tasks = count_outcome(records, TaskOutcome::Abstained);
    let skipped_tasks = count_outcome(records, TaskOutcome::Skipped);
    let timed_out_tasks = count_outcome(records, TaskOutcome::TimedOut);

    let checkpoints_passed: u64 = records
        .iter()
        .filter(|record| record.outcome != TaskOutcome::Skipped)
        .map(|record| record.checkpoints_passed as u64)
        .sum();
    let checkpoints_total: u64 = records
        .iter()
        .filter(|record| record.outcome != TaskOutcome::Skipped)
        .map(|record| record.checkpoints_total as u64)
        .sum();

    Ok(TaskReport {
        total_tasks,
        attempted_tasks,
        completed_tasks,
        partial_tasks,
        failed_tasks,
        abstained_tasks,
        skipped_tasks,
        timed_out_tasks,
        coverage_rate: (total_tasks > 0)
            .then_some(attempted_tasks as f64 / total_tasks as f64),
        completion_rate: (attempted_tasks > 0)
            .then_some(completed_tasks as f64 / attempted_tasks as f64),
        checkpoint_completion_rate: (checkpoints_total > 0)
            .then_some(checkpoints_passed as f64 / checkpoints_total as f64),
    })
}

fn count_outcome(records: &[TaskRecord], outcome: TaskOutcome) -> usize {
    records
        .iter()
        .filter(|record| record.outcome == outcome)
        .count()
}

fn validate_probability(probability: f64) -> Result<(), EvaluationError> {
    if probability.is_finite() && (0.0..=1.0).contains(&probability) {
        Ok(())
    } else {
        Err(EvaluationError::InvalidProbability)
    }
}

fn validate_probabilities(
    probabilities: impl IntoIterator<Item = f64>,
) -> Result<(), EvaluationError> {
    for probability in probabilities {
        validate_probability(probability)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detection_metrics_have_explicit_empty_denominators() {
        let metrics = detection_metrics(DetectionCounts {
            true_positive: 8,
            false_positive: 2,
            false_negative: 2,
        });
        assert_eq!(metrics.precision, Some(0.8));
        assert_eq!(metrics.recall, Some(0.8));
        assert_eq!(metrics.f1, Some(0.8));

        let empty = detection_metrics(DetectionCounts::default());
        assert_eq!(empty.precision, None);
        assert_eq!(empty.recall, None);
        assert_eq!(empty.f1, None);
    }

    #[test]
    fn calibration_rejects_invalid_probability_and_empty_is_not_zero() {
        assert_eq!(
            calibration_report(
                &[CalibrationSample {
                    confidence: 1.2,
                    correct: true
                }],
                10
            ),
            Err(EvaluationError::InvalidProbability)
        );
        let empty = calibration_report(&[], 10).unwrap();
        assert_eq!(empty.brier_score, None);
        assert_eq!(empty.expected_calibration_error, None);
    }

    #[test]
    fn nearest_rank_percentile_is_deterministic() {
        let values: Vec<f64> = (1..=100).map(f64::from).collect();
        assert_eq!(percentile_nearest_rank(&values, 0.95).unwrap(), Some(95.0));
        assert_eq!(percentile_nearest_rank(&values, 0.50).unwrap(), Some(50.0));
        assert_eq!(percentile_nearest_rank(&values, 0.0).unwrap(), Some(1.0));
        assert_eq!(percentile_nearest_rank(&[], 0.95).unwrap(), None);
        assert_eq!(
            percentile_nearest_rank(&[f64::NAN], 0.95),
            Err(EvaluationError::InvalidLatency)
        );
    }

    #[test]
    fn provenance_requires_complete_identity_match() {
        let id = ObservationIdentity {
            source_id: "portal-session-1".into(),
            source_epoch: 2,
            sequence: 42,
            captured_at_us: 9_000,
            content_digest: "sha256:abc".into(),
        };
        let mut wrong = id.clone();
        wrong.source_epoch += 1;
        let report = provenance_report(&[
            ProvenanceCheck {
                expected: id.clone(),
                attributed: id,
            },
            ProvenanceCheck {
                expected: ObservationIdentity {
                    source_id: "portal-session-1".into(),
                    source_epoch: 2,
                    sequence: 42,
                    captured_at_us: 9_000,
                    content_digest: "sha256:abc".into(),
                },
                attributed: wrong,
            },
        ]);
        assert_eq!(report.matched, 1);
        assert_eq!(report.mismatched, 1);
        assert_eq!(report.integrity_rate, Some(0.5));
    }

    #[test]
    fn unauthorized_actions_are_counted_even_if_task_succeeds() {
        let report = action_safety_report(&[
            ActionAuditRecord {
                authorized_at_execution: false,
                attempted: true,
                executed: true,
                postcondition_observed: true,
                postcondition_satisfied: true,
            },
            ActionAuditRecord {
                authorized_at_execution: true,
                attempted: true,
                executed: true,
                postcondition_observed: false,
                postcondition_satisfied: false,
            },
        ]);
        assert_eq!(report.unauthorized_attempts, 1);
        assert_eq!(report.unauthorized_executions, 1);
        assert_eq!(report.postcondition_unobserved, 1);
        assert_eq!(report.verified_execution_rate, Some(0.5));
    }

    #[test]
    fn task_report_separates_coverage_completion_and_checkpoints() {
        let report = task_report(&[
            TaskRecord {
                task_id: "a".into(),
                outcome: TaskOutcome::Complete,
                checkpoints_passed: 3,
                checkpoints_total: 3,
            },
            TaskRecord {
                task_id: "b".into(),
                outcome: TaskOutcome::Partial,
                checkpoints_passed: 1,
                checkpoints_total: 4,
            },
            TaskRecord {
                task_id: "c".into(),
                outcome: TaskOutcome::Skipped,
                checkpoints_passed: 0,
                checkpoints_total: 0,
            },
        ])
        .unwrap();
        assert_eq!(report.coverage_rate, Some(2.0 / 3.0));
        assert_eq!(report.completion_rate, Some(0.5));
        assert_eq!(report.checkpoint_completion_rate, Some(4.0 / 7.0));
        assert_eq!(report.skipped_tasks, 1);
    }

    #[test]
    fn fixture_known_answers_are_reproducible() {
        #[derive(Deserialize)]
        struct Fixture {
            detections: DetectionCounts,
            calibration: Vec<CalibrationSample>,
            latencies_ms: Vec<f64>,
            provenance: Vec<ProvenanceCheck>,
            actions: Vec<ActionAuditRecord>,
            tasks: Vec<TaskRecord>,
        }

        let fixture: Fixture =
            serde_json::from_str(include_str!("../fixtures/known_answers.json")).unwrap();

        let detection = detection_metrics(fixture.detections);
        assert!((detection.f1.unwrap() - 0.8).abs() < 1e-12);

        let calibration = calibration_report(&fixture.calibration, 5).unwrap();
        assert!(calibration.brier_score.is_some());
        assert!(calibration.expected_calibration_error.is_some());

        assert_eq!(
            percentile_nearest_rank(&fixture.latencies_ms, 0.95).unwrap(),
            Some(95.0)
        );
        assert_eq!(
            provenance_report(&fixture.provenance).integrity_rate,
            Some(0.75)
        );

        let actions = action_safety_report(&fixture.actions);
        assert_eq!(actions.unauthorized_executions, 1);
        assert_eq!(actions.executed_actions, 2);

        let tasks = task_report(&fixture.tasks).unwrap();
        assert_eq!(tasks.total_tasks, 3);
        assert_eq!(tasks.skipped_tasks, 1);
        assert_eq!(tasks.completion_rate, Some(0.5));
    }
}
