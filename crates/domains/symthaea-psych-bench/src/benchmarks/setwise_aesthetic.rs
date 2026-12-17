// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! Setwise comparative aesthetic evaluation.
//!
//! This module supports both Top-1 (select the best candidate) and
//! Top-and-Bottom-1 (select both the best and worst) task protocols. Each task
//! is evaluated over three independently shuffled candidate presentations.
//!
//! The scorer is model- and modality-independent. It records the exact option
//! order shown to the model, making position bias and permutation sensitivity
//! measurable. Multiple accepted best/worst IDs preserve consensus ties.
//!
//! This is an evaluator primitive, not a VAB dataset adapter or benchmark
//! result. Any SOTA comparison requires a pinned VAB release, its exact task
//! protocol, official split, and matched scoring implementation.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// The setwise judgement requested for a task.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetwiseEvaluationMode {
    /// Select only the best candidate.
    Top1,
    /// Select both the best and worst candidates.
    TopAndBottom1,
}

/// Consensus labels and candidate membership for one setwise aesthetic task.
///
/// Multiple accepted best/worst IDs support genuine consensus ties. For
/// Top1 tasks, `accepted_worst_ids` must be empty. For TopAndBottom1 tasks,
/// both endpoint sets must be non-empty and disjoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetwiseAestheticTask {
    pub task_id: String,
    pub mode: SetwiseEvaluationMode,
    pub candidate_ids: Vec<String>,
    pub accepted_best_ids: Vec<String>,
    pub accepted_worst_ids: Vec<String>,
}

/// One model response to one shuffled presentation of a setwise task.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetwiseAestheticPrediction {
    pub task_id: String,
    /// Presentation index. The protocol requires 0, 1, and 2.
    pub permutation_index: u8,
    /// Exact candidate order displayed to the model.
    pub shown_candidate_ids: Vec<String>,
    pub predicted_best_id: String,
    /// Required only for TopAndBottom1 tasks.
    pub predicted_worst_id: Option<String>,
}

/// Metrics retain the Top1 and TopAndBottom1 estimands separately.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SetwiseAestheticMetrics {
    pub tasks: usize,
    pub responses: usize,
    /// Mean best-candidate accuracy over all responses (ap@1 for Top1).
    pub top1_ap_at_1: f64,
    /// Fraction of tasks with the best candidate correct in all 3 permutations.
    pub top1_pass_3: f64,
    /// Fraction of tasks with the same predicted best ID across all 3 permutations.
    pub top1_order_consistency: f64,
    /// Number of TopAndBottom1 tasks included in the joint endpoint metrics.
    pub top_and_bottom_tasks: usize,
    /// Mean joint best-and-worst accuracy over TopAndBottom1 responses.
    /// None when the evaluation contains no TopAndBottom1 tasks.
    pub top_and_bottom_ap_at_1: Option<f64>,
    /// Fraction of TopAndBottom1 tasks with both endpoints correct in all 3 permutations.
    pub top_and_bottom_pass_3: Option<f64>,
    /// Fraction of TopAndBottom1 tasks with the same predicted endpoint pair across permutations.
    pub top_and_bottom_order_consistency: Option<f64>,
}

/// Invalid data are rejected rather than silently repaired or dropped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SetwiseAestheticError {
    EmptyTasks,
    EmptyPredictions,
    EmptyTaskId { index: usize },
    DuplicateTaskId { task_id: String },
    TooFewCandidates { task_id: String },
    EmptyCandidateId { task_id: String },
    DuplicateCandidateId { task_id: String, candidate_id: String },
    EmptyConsensus { task_id: String, endpoint: &'static str },
    UnexpectedConsensus { task_id: String, endpoint: &'static str },
    ConsensusCandidateMissing {
        task_id: String,
        candidate_id: String,
        endpoint: &'static str,
    },
    OverlappingConsensusEndpoints { task_id: String, candidate_id: String },
    UnknownTaskPrediction { task_id: String },
    DuplicatePermutation { task_id: String, permutation_index: u8 },
    MissingPermutation { task_id: String, permutation_index: u8 },
    InvalidPermutationIndex { task_id: String, permutation_index: u8 },
    RepeatedPresentationOrder { task_id: String },
    WrongCandidateCount {
        task_id: String,
        permutation_index: u8,
        expected: usize,
        actual: usize,
    },
    CandidateMissingFromPresentation {
        task_id: String,
        permutation_index: u8,
        candidate_id: String,
    },
    UnexpectedCandidateInPresentation {
        task_id: String,
        permutation_index: u8,
        candidate_id: String,
    },
    DuplicatePresentedCandidate {
        task_id: String,
        permutation_index: u8,
        candidate_id: String,
    },
    InvalidPredictedBest { task_id: String, candidate_id: String },
    MissingPredictedWorst { task_id: String },
    UnexpectedPredictedWorst { task_id: String, candidate_id: String },
    InvalidPredictedWorst { task_id: String, candidate_id: String },
    SamePredictedBestAndWorst { task_id: String, candidate_id: String },
}

impl fmt::Display for SetwiseAestheticError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyTasks => write!(f, "at least one setwise aesthetic task is required"),
            Self::EmptyPredictions => write!(f, "at least one setwise prediction is required"),
            Self::EmptyTaskId { index } => write!(f, "task ID at index {index} is empty"),
            Self::DuplicateTaskId { task_id } => write!(f, "duplicate task ID {task_id}"),
            Self::TooFewCandidates { task_id } => write!(f, "task {task_id} must contain at least two candidates"),
            Self::EmptyCandidateId { task_id } => write!(f, "task {task_id} contains an empty candidate ID"),
            Self::DuplicateCandidateId { task_id, candidate_id } => {
                write!(f, "task {task_id} repeats candidate {candidate_id}")
            }
            Self::EmptyConsensus { task_id, endpoint } => {
                write!(f, "task {task_id} has no accepted {endpoint} candidates")
            }
            Self::UnexpectedConsensus { task_id, endpoint } => {
                write!(f, "Top1 task {task_id} must not supply {endpoint} consensus labels")
            }
            Self::ConsensusCandidateMissing { task_id, candidate_id, endpoint } => {
                write!(f, "task {task_id} {endpoint} candidate {candidate_id} is not in the candidate set")
            }
            Self::OverlappingConsensusEndpoints { task_id, candidate_id } => {
                write!(f, "task {task_id} marks {candidate_id} as both best and worst")
            }
            Self::UnknownTaskPrediction { task_id } => write!(f, "prediction references unknown task {task_id}"),
            Self::DuplicatePermutation { task_id, permutation_index } => {
                write!(f, "task {task_id} repeats permutation {permutation_index}")
            }
            Self::MissingPermutation { task_id, permutation_index } => {
                write!(f, "task {task_id} is missing permutation {permutation_index}")
            }
            Self::InvalidPermutationIndex { task_id, permutation_index } => {
                write!(f, "task {task_id} has invalid permutation index {permutation_index}; expected 0, 1, or 2")
            }
            Self::RepeatedPresentationOrder { task_id } => {
                write!(f, "task {task_id} must use three distinct candidate presentations")
            }
            Self::WrongCandidateCount { task_id, permutation_index, expected, actual } => write!(
                f,
                "task {task_id} permutation {permutation_index} shows {actual} candidates; expected {expected}"
            ),
            Self::CandidateMissingFromPresentation { task_id, permutation_index, candidate_id } => {
                write!(f, "task {task_id} permutation {permutation_index} omits candidate {candidate_id}")
            }
            Self::UnexpectedCandidateInPresentation { task_id, permutation_index, candidate_id } => {
                write!(f, "task {task_id} permutation {permutation_index} contains unknown candidate {candidate_id}")
            }
            Self::DuplicatePresentedCandidate { task_id, permutation_index, candidate_id } => {
                write!(f, "task {task_id} permutation {permutation_index} repeats candidate {candidate_id}")
            }
            Self::InvalidPredictedBest { task_id, candidate_id } => {
                write!(f, "task {task_id} predicts unavailable best candidate {candidate_id}")
            }
            Self::MissingPredictedWorst { task_id } => {
                write!(f, "TopAndBottom1 task {task_id} is missing a worst-candidate prediction")
            }
            Self::UnexpectedPredictedWorst { task_id, candidate_id } => {
                write!(f, "Top1 task {task_id} unexpectedly predicts worst candidate {candidate_id}")
            }
            Self::InvalidPredictedWorst { task_id, candidate_id } => {
                write!(f, "task {task_id} predicts unavailable worst candidate {candidate_id}")
            }
            Self::SamePredictedBestAndWorst { task_id, candidate_id } => {
                write!(f, "task {task_id} predicts {candidate_id} as both best and worst")
            }
        }
    }
}

impl std::error::Error for SetwiseAestheticError {}

/// Score setwise aesthetic judgements over three shuffled presentations.
///
/// `top1_ap_at_1` is the mean best-choice accuracy across presentations.
/// `top1_pass_3` requires the best choice to be correct in all three presentations.
/// For TopAndBottom1 tasks, the corresponding metrics require both endpoints
/// to be correct. Membership in an accepted consensus set counts as correct.
///
/// All three presentations must contain exactly the candidate set, and their
/// displayed orders must be distinct. This detects position sensitivity; it
/// does not require answers to differ when the order changes.
pub fn score_setwise_aesthetics(
    tasks: &[SetwiseAestheticTask],
    predictions: &[SetwiseAestheticPrediction],
) -> Result<SetwiseAestheticMetrics, SetwiseAestheticError> {
    if tasks.is_empty() {
        return Err(SetwiseAestheticError::EmptyTasks);
    }
    if predictions.is_empty() {
        return Err(SetwiseAestheticError::EmptyPredictions);
    }

    let mut task_by_id = BTreeMap::new();
    let mut best_sets: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    let mut worst_sets: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();

    for (index, task) in tasks.iter().enumerate() {
        if task.task_id.trim().is_empty() {
            return Err(SetwiseAestheticError::EmptyTaskId { index });
        }
        if task_by_id.insert(task.task_id.as_str(), task).is_some() {
            return Err(SetwiseAestheticError::DuplicateTaskId {
                task_id: task.task_id.clone(),
            });
        }
        if task.candidate_ids.len() < 2 {
            return Err(SetwiseAestheticError::TooFewCandidates {
                task_id: task.task_id.clone(),
            });
        }

        let mut candidates = BTreeSet::new();
        for candidate_id in &task.candidate_ids {
            if candidate_id.trim().is_empty() {
                return Err(SetwiseAestheticError::EmptyCandidateId {
                    task_id: task.task_id.clone(),
                });
            }
            if !candidates.insert(candidate_id.as_str()) {
                return Err(SetwiseAestheticError::DuplicateCandidateId {
                    task_id: task.task_id.clone(),
                    candidate_id: candidate_id.clone(),
                });
            }
        }

        if task.accepted_best_ids.is_empty() {
            return Err(SetwiseAestheticError::EmptyConsensus {
                task_id: task.task_id.clone(),
                endpoint: "best",
            });
        }
        let mut accepted_best = BTreeSet::new();
        for candidate_id in &task.accepted_best_ids {
            if !candidates.contains(candidate_id.as_str()) {
                return Err(SetwiseAestheticError::ConsensusCandidateMissing {
                    task_id: task.task_id.clone(),
                    candidate_id: candidate_id.clone(),
                    endpoint: "best",
                });
            }
            accepted_best.insert(candidate_id.as_str());
        }
        best_sets.insert(task.task_id.as_str(), accepted_best);

        match task.mode {
            SetwiseEvaluationMode::Top1 => {
                if !task.accepted_worst_ids.is_empty() {
                    return Err(SetwiseAestheticError::UnexpectedConsensus {
                        task_id: task.task_id.clone(),
                        endpoint: "worst",
                    });
                }
            }
            SetwiseEvaluationMode::TopAndBottom1 => {
                if task.accepted_worst_ids.is_empty() {
                    return Err(SetwiseAestheticError::EmptyConsensus {
                        task_id: task.task_id.clone(),
                        endpoint: "worst",
                    });
                }
                let mut accepted_worst = BTreeSet::new();
                for candidate_id in &task.accepted_worst_ids {
                    if !candidates.contains(candidate_id.as_str()) {
                        return Err(SetwiseAestheticError::ConsensusCandidateMissing {
                            task_id: task.task_id.clone(),
                            candidate_id: candidate_id.clone(),
                            endpoint: "worst",
                        });
                    }
                    accepted_worst.insert(candidate_id.as_str());
                }
                let overlap: Vec<_> = best_sets[task.task_id.as_str()]
                    .intersection(&accepted_worst)
                    .copied()
                    .collect();
                if let Some(candidate_id) = overlap.first() {
                    return Err(SetwiseAestheticError::OverlappingConsensusEndpoints {
                        task_id: task.task_id.clone(),
                        candidate_id: (*candidate_id).to_owned(),
                    });
                }
                worst_sets.insert(task.task_id.as_str(), accepted_worst);
            }
        }
    }

    let mut predictions_by_task: BTreeMap<&str, [Option<&SetwiseAestheticPrediction>; 3]> =
        BTreeMap::new();
    for prediction in predictions {
        if !task_by_id.contains_key(prediction.task_id.as_str()) {
            return Err(SetwiseAestheticError::UnknownTaskPrediction {
                task_id: prediction.task_id.clone(),
            });
        }
        if prediction.permutation_index > 2 {
            return Err(SetwiseAestheticError::InvalidPermutationIndex {
                task_id: prediction.task_id.clone(),
                permutation_index: prediction.permutation_index,
            });
        }
        let slots = predictions_by_task
            .entry(prediction.task_id.as_str())
            .or_insert([None, None, None]);
        let slot = prediction.permutation_index as usize;
        if slots[slot].is_some() {
            return Err(SetwiseAestheticError::DuplicatePermutation {
                task_id: prediction.task_id.clone(),
                permutation_index: prediction.permutation_index,
            });
        }
        slots[slot] = Some(prediction);
    }

    for task in tasks {
        let slots = predictions_by_task.get(task.task_id.as_str());
        for permutation_index in 0..3 {
            if slots
                .and_then(|values| values[permutation_index])
                .is_none()
            {
                return Err(SetwiseAestheticError::MissingPermutation {
                    task_id: task.task_id.clone(),
                    permutation_index: permutation_index as u8,
                });
            }
        }
    }
    if predictions.len() != tasks.len() * 3 {
        // Unknown tasks and duplicate task/permutation rows were handled above.
        return Err(SetwiseAestheticError::EmptyPredictions);
    }

    let mut best_hits = 0usize;
    let mut best_pass_tasks = 0usize;
    let mut best_order_consistent_tasks = 0usize;
    let mut tb_responses = 0usize;
    let mut tb_joint_hits = 0usize;
    let mut tb_pass_tasks = 0usize;
    let mut tb_order_consistent_tasks = 0usize;

    for task in tasks {
        let slots = predictions_by_task
            .get(task.task_id.as_str())
            .expect("three task permutations were validated above");
        let candidates: BTreeSet<&str> =
            task.candidate_ids.iter().map(String::as_str).collect();
        let mut task_best_all = true;
        let mut best_ids = Vec::with_capacity(3);
        let mut endpoint_pairs = Vec::with_capacity(3);
        let mut task_tb_all = true;

        for permutation_index in 0..3 {
            let prediction = slots[permutation_index]
                .expect("three task permutations were validated above");
            validate_presentation(prediction, &candidates, task.candidate_ids.len())?;

            if !candidates.contains(prediction.predicted_best_id.as_str()) {
                return Err(SetwiseAestheticError::InvalidPredictedBest {
                    task_id: task.task_id.clone(),
                    candidate_id: prediction.predicted_best_id.clone(),
                });
            }

            let best_hit = best_sets[task.task_id.as_str()]
                .contains(prediction.predicted_best_id.as_str());
            best_hits += if best_hit { 1 } else { 0 };
            task_best_all &= best_hit;
            best_ids.push(prediction.predicted_best_id.as_str());

            match task.mode {
                SetwiseEvaluationMode::Top1 => {
                    if let Some(worst_id) = &prediction.predicted_worst_id {
                        return Err(SetwiseAestheticError::UnexpectedPredictedWorst {
                            task_id: task.task_id.clone(),
                            candidate_id: worst_id.clone(),
                        });
                    }
                }
                SetwiseEvaluationMode::TopAndBottom1 => {
                    let worst_id = prediction.predicted_worst_id.as_ref().ok_or_else(|| {
                        SetwiseAestheticError::MissingPredictedWorst {
                            task_id: task.task_id.clone(),
                        }
                    })?;
                    if !candidates.contains(worst_id.as_str()) {
                        return Err(SetwiseAestheticError::InvalidPredictedWorst {
                            task_id: task.task_id.clone(),
                            candidate_id: worst_id.clone(),
                        });
                    }
                    if prediction.predicted_best_id == *worst_id {
                        return Err(SetwiseAestheticError::SamePredictedBestAndWorst {
                            task_id: task.task_id.clone(),
                            candidate_id: worst_id.clone(),
                        });
                    }
                    let worst_hit = worst_sets[task.task_id.as_str()].contains(worst_id.as_str());
                    tb_responses += 1;
                    tb_joint_hits += if best_hit && worst_hit { 1 } else { 0 };
                    task_tb_all &= best_hit && worst_hit;
                    endpoint_pairs.push((
                        prediction.predicted_best_id.as_str(),
                        worst_id.as_str(),
                    ));
                }
            }
        }

        best_pass_tasks += if task_best_all { 1 } else { 0 };
        best_order_consistent_tasks += if best_ids[0] == best_ids[1] && best_ids[1] == best_ids[2] {
            1
        } else {
            0
        };

        if task.mode == SetwiseEvaluationMode::TopAndBottom1 {
            tb_pass_tasks += if task_tb_all { 1 } else { 0 };
            tb_order_consistent_tasks += if endpoint_pairs[0] == endpoint_pairs[1]
                && endpoint_pairs[1] == endpoint_pairs[2]
            {
                1
            } else {
                0
            };
        }
    }

    let responses = predictions.len();
    let tasks_count = tasks.len();
    let top1_denominator = responses as f64;
    let tb_tasks = tasks
        .iter()
        .filter(|task| task.mode == SetwiseEvaluationMode::TopAndBottom1)
        .count();

    Ok(SetwiseAestheticMetrics {
        tasks: tasks_count,
        responses,
        top1_ap_at_1: best_hits as f64 / top1_denominator,
        top1_pass_3: best_pass_tasks as f64 / tasks_count as f64,
        top1_order_consistency: best_order_consistent_tasks as f64 / tasks_count as f64,
        top_and_bottom_tasks: tb_tasks,
        top_and_bottom_ap_at_1: if tb_responses > 0 {
            Some(tb_joint_hits as f64 / tb_responses as f64)
        } else {
            None
        },
        top_and_bottom_pass_3: if tb_tasks > 0 {
            Some(tb_pass_tasks as f64 / tb_tasks as f64)
        } else {
            None
        },
        top_and_bottom_order_consistency: if tb_tasks > 0 {
            Some(tb_order_consistent_tasks as f64 / tb_tasks as f64)
        } else {
            None
        },
    })
}

fn validate_presentation(
    prediction: &SetwiseAestheticPrediction,
    candidates: &BTreeSet<&str>,
    expected_count: usize,
) -> Result<(), SetwiseAestheticError> {
    if prediction.shown_candidate_ids.len() != expected_count {
        return Err(SetwiseAestheticError::WrongCandidateCount {
            task_id: prediction.task_id.clone(),
            permutation_index: prediction.permutation_index,
            expected: expected_count,
            actual: prediction.shown_candidate_ids.len(),
        });
    }

    let mut seen = BTreeSet::new();
    for candidate_id in &prediction.shown_candidate_ids {
        if !seen.insert(candidate_id.as_str()) {
            return Err(SetwiseAestheticError::DuplicatePresentedCandidate {
                task_id: prediction.task_id.clone(),
                permutation_index: prediction.permutation_index,
                candidate_id: candidate_id.clone(),
            });
        }
        if !candidates.contains(candidate_id.as_str()) {
            return Err(SetwiseAestheticError::UnexpectedCandidateInPresentation {
                task_id: prediction.task_id.clone(),
                permutation_index: prediction.permutation_index,
                candidate_id: candidate_id.clone(),
            });
        }
    }
    for candidate_id in candidates {
        if !seen.contains(candidate_id) {
            return Err(SetwiseAestheticError::CandidateMissingFromPresentation {
                task_id: prediction.task_id.clone(),
                permutation_index: prediction.permutation_index,
                candidate_id: (*candidate_id).to_owned(),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task(mode: SetwiseEvaluationMode) -> SetwiseAestheticTask {
        SetwiseAestheticTask {
            task_id: "landscape-01".to_owned(),
            mode,
            candidate_ids: vec!["a".to_owned(), "b".to_owned(), "c".to_owned(), "d".to_owned()],
            accepted_best_ids: vec!["b".to_owned()],
            accepted_worst_ids: if mode == SetwiseEvaluationMode::TopAndBottom1 {
                vec!["d".to_owned()]
            } else {
                Vec::new()
            },
        }
    }

    fn prediction(
        permutation_index: u8,
        shown: &[&str],
        best: &str,
        worst: Option<&str>,
    ) -> SetwiseAestheticPrediction {
        SetwiseAestheticPrediction {
            task_id: "landscape-01".to_owned(),
            permutation_index,
            shown_candidate_ids: shown.iter().map(|id| (*id).to_owned()).collect(),
            predicted_best_id: best.to_owned(),
            predicted_worst_id: worst.map(str::to_owned),
        }
    }

    #[test]
    fn top1_protocol_scores_three_distinct_shuffles() {
        let predictions = vec![
            prediction(0, &["a", "b", "c", "d"], "b", None),
            prediction(1, &["d", "c", "b", "a"], "b", None),
            prediction(2, &["c", "a", "d", "b"], "b", None),
        ];
        let metrics = score_setwise_aesthetics(
            &[task(SetwiseEvaluationMode::Top1)],
            &predictions,
        )
        .unwrap();
        assert_eq!(metrics.top1_ap_at_1, 1.0);
        assert_eq!(metrics.top1_pass_3, 1.0);
        assert_eq!(metrics.top_and_bottom_tasks, 0);
        assert_eq!(metrics.top_and_bottom_ap_at_1, None);
    }

    #[test]
    fn top_and_bottom_protocol_scores_both_endpoints() {
        let predictions = vec![
            prediction(0, &["a", "b", "c", "d"], "b", Some("d")),
            prediction(1, &["d", "c", "b", "a"], "b", Some("d")),
            prediction(2, &["c", "a", "d", "b"], "b", Some("d")),
        ];
        let metrics = score_setwise_aesthetics(
            &[task(SetwiseEvaluationMode::TopAndBottom1)],
            &predictions,
        )
        .unwrap();
        assert_eq!(metrics.top1_ap_at_1, 1.0);
        assert_eq!(metrics.top1_pass_3, 1.0);
        assert_eq!(metrics.top_and_bottom_ap_at_1, Some(1.0));
        assert_eq!(metrics.top_and_bottom_pass_3, Some(1.0));
        assert_eq!(metrics.top_and_bottom_order_consistency, Some(1.0));
    }

    #[test]
    fn detects_position_bias_under_shuffled_candidate_orders() {
        let predictions = vec![
            prediction(0, &["a", "b", "c", "d"], "a", Some("d")),
            prediction(1, &["d", "c", "b", "a"], "d", Some("a")),
            prediction(2, &["c", "a", "d", "b"], "c", Some("b")),
        ];
        let metrics = score_setwise_aesthetics(
            &[task(SetwiseEvaluationMode::TopAndBottom1)],
            &predictions,
        )
        .unwrap();
        assert_eq!(metrics.top1_ap_at_1, 0.0);
        assert_eq!(metrics.top1_pass_3, 0.0);
        assert_eq!(metrics.top1_order_consistency, 0.0);
        assert_eq!(metrics.top_and_bottom_ap_at_1, Some(0.0));
    }

    #[test]
    fn accepted_consensus_ties_are_preserved() {
        let mut tied = task(SetwiseEvaluationMode::TopAndBottom1);
        tied.accepted_best_ids = vec!["a".to_owned(), "b".to_owned()];
        tied.accepted_worst_ids = vec!["c".to_owned(), "d".to_owned()];
        let predictions = vec![
            prediction(0, &["a", "b", "c", "d"], "a", Some("d")),
            prediction(1, &["d", "c", "b", "a"], "b", Some("c")),
            prediction(2, &["c", "a", "d", "b"], "a", Some("d")),
        ];
        let metrics = score_setwise_aesthetics(&[tied], &predictions).unwrap();
        assert_eq!(metrics.top1_pass_3, 1.0);
        assert_eq!(metrics.top_and_bottom_pass_3, Some(1.0));
    }

    #[test]
    fn rejects_incomplete_permutation_coverage() {
        let error = score_setwise_aesthetics(
            &[task(SetwiseEvaluationMode::Top1)],
            &[
                prediction(0, &["a", "b", "c", "d"], "b", None),
                prediction(1, &["d", "c", "b", "a"], "b", None),
            ],
        )
        .unwrap_err();
        assert!(matches!(error, SetwiseAestheticError::MissingPermutation { .. }));
    }

    #[test]
    fn rejects_repeated_candidate_order() {
        let error = score_setwise_aesthetics(
            &[task(SetwiseEvaluationMode::Top1)],
            &[
                prediction(0, &["a", "b", "c", "d"], "b", None),
                prediction(1, &["a", "b", "c", "d"], "b", None),
                prediction(2, &["c", "a", "d", "b"], "b", None),
            ],
        )
        .unwrap_err();
        assert!(matches!(error, SetwiseAestheticError::RepeatedPresentationOrder { .. }));
    }

    #[test]
    fn rejects_duplicate_candidates_in_a_presentation() {
        let error = score_setwise_aesthetics(
            &[task(SetwiseEvaluationMode::Top1)],
            &[
                prediction(0, &["a", "a", "c", "d"], "b", None),
                prediction(1, &["d", "c", "b", "a"], "b", None),
                prediction(2, &["c", "a", "d", "b"], "b", None),
            ],
        )
        .unwrap_err();
        assert!(matches!(
            error,
            SetwiseAestheticError::DuplicatePresentedCandidate { .. }
        ));
    }

    #[test]
    fn rejects_best_and_worst_overlap_in_truth() {
        let mut invalid = task(SetwiseEvaluationMode::TopAndBottom1);
        invalid.accepted_worst_ids = vec!["b".to_owned()];
        let predictions = vec![
            prediction(0, &["a", "b", "c", "d"], "b", Some("d")),
            prediction(1, &["d", "c", "b", "a"], "b", Some("d")),
            prediction(2, &["c", "a", "d", "b"], "b", Some("d")),
        ];
        let error = score_setwise_aesthetics(&[invalid], &predictions).unwrap_err();
        assert!(matches!(
            error,
            SetwiseAestheticError::OverlappingConsensusEndpoints { .. }
        ));
    }
}
