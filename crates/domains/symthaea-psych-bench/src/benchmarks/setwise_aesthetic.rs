// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! Setwise comparative aesthetic evaluation.
//!
//! This module implements a scorer for tasks in which a model must select the
//! best candidate, or both the best and worst candidate, from a matched set.
//! It is designed to support VAB-style evaluations with three independently
//! shuffled presentations of each task.
//!
//! The scorer is deliberately independent of any model or modality. A task
//! supplies candidate IDs and one or more accepted human-consensus best/worst
//! IDs. Each response records the exact candidate order shown to the model.
//! This makes position bias and order sensitivity observable.
//!
//! This is an evaluator primitive, not a VAB dataset adapter, model result, or
//! human-normed claim. The VAB paper's reported 26.5% strict best-and-worst
//! result and 68.9% expert-human result are reference values only; comparisons
//! require the exact task release, protocol, and scoring definition.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Consensus labels and candidate membership for one setwise aesthetic task.
///
/// Multiple accepted best/worst IDs are supported so that a future dataset
/// can preserve genuine consensus ties rather than forcing an arbitrary winner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetwiseAestheticTask {
    pub task_id: String,
    pub candidate_ids: Vec<String>,
    pub accepted_best_ids: Vec<String>,
    pub accepted_worst_ids: Vec<String>,
}

/// One model response to one presentation of a setwise task.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetwiseAestheticPrediction {
    pub task_id: String,
    /// Presentation index. The current VAB-style protocol requires 0, 1, and 2.
    pub permutation_index: u8,
    /// Exact candidate order displayed to the model.
    pub shown_candidate_ids: Vec<String>,
    pub predicted_best_id: String,
    pub predicted_worst_id: String,
}

/// VAB-style metrics from three shuffled presentations per task.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SetwiseAestheticMetrics {
    pub tasks: usize,
    pub responses: usize,
    /// Mean best-candidate accuracy across all shuffled presentations (ap@1).
    pub best_ap_at_1: f64,
    /// Fraction of tasks with the accepted best candidate selected in all 3 presentations.
    pub best_pass_3: f64,
    /// Mean joint best-and-worst accuracy across all presentations.
    pub best_worst_ap_at_1: f64,
    /// Fraction of tasks with both best and worst correct in all 3 presentations.
    pub best_worst_pass_3: f64,
    /// Fraction of tasks for which the predicted best ID is unchanged across permutations.
    pub best_choice_order_consistency: f64,
    /// Fraction of tasks for which both predicted endpoints are unchanged across permutations.
    pub best_worst_order_consistency: f64,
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
            Self::TooFewCandidates { task_id } => {
                write!(f, "task {task_id} must contain at least two candidates")
            }
            Self::EmptyCandidateId { task_id } => {
                write!(f, "task {task_id} contains an empty candidate ID")
            }
            Self::DuplicateCandidateId { task_id, candidate_id } => {
                write!(f, "task {task_id} repeats candidate {candidate_id}")
            }
            Self::EmptyConsensus { task_id, endpoint } => {
                write!(f, "task {task_id} has no accepted {endpoint} candidates")
            }
            Self::ConsensusCandidateMissing { task_id, candidate_id, endpoint } => {
                write!(f, "task {task_id} {endpoint} candidate {candidate_id} is not in the candidate set")
            }
            Self::OverlappingConsensusEndpoints { task_id, candidate_id } => {
                write!(f, "task {task_id} marks {candidate_id} as both best and worst")
            }
            Self::UnknownTaskPrediction { task_id } => {
                write!(f, "prediction references unknown task {task_id}")
            }
            Self::DuplicatePermutation { task_id, permutation_index } => {
                write!(f, "task {task_id} repeats permutation {permutation_index}")
            }
            Self::MissingPermutation { task_id, permutation_index } => {
                write!(f, "task {task_id} is missing permutation {permutation_index}")
            }
            Self::InvalidPermutationIndex { task_id, permutation_index } => {
                write!(f, "task {task_id} has invalid permutation index {permutation_index}; expected 0, 1, or 2")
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

/// Score best-only and best-plus-worst setwise selection over three shuffled
/// presentations per task.
///
/// `best_ap_at_1` is mean best-choice accuracy over all responses.
/// `best_pass_3` is the strict task-level score: all three best choices must
/// be accepted. The corresponding joint metrics require both endpoints to be
/// accepted. If the dataset contains consensus ties, membership in the
/// accepted-ID set is counted as correct.
///
/// The three presented orders must each be valid candidate permutations and
/// use distinct orders. This is a position-bias control, not a requirement
/// that the model's answer must be identical under permutations.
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

        for (endpoint, accepted) in [
            ("best", &task.accepted_best_ids),
            ("worst", &task.accepted_worst_ids),
        ] {
            if accepted.is_empty() {
                return Err(SetwiseAestheticError::EmptyConsensus {
                    task_id: task.task_id.clone(),
                    endpoint,
                });
            }
            let mut unique = BTreeSet::new();
            for candidate_id in accepted {
                if !candidates.contains(candidate_id.as_str()) {
                    return Err(SetwiseAestheticError::ConsensusCandidateMissing {
                        task_id: task.task_id.clone(),
                        candidate_id: candidate_id.clone(),
                        endpoint,
                    });
                }
                unique.insert(candidate_id.as_str());
            }
            if endpoint == "best" {
                best_sets.insert(task.task_id.as_str(), unique);
            } else {
                worst_sets.insert(task.task_id.as_str(), unique);
            }
        }

        let overlap: Vec<_> = best_sets[task.task_id.as_str()]
            .intersection(&worst_sets[task.task_id.as_str()])
            .copied()
            .collect();
        if let Some(candidate_id) = overlap.first() {
            return Err(SetwiseAestheticError::OverlappingConsensusEndpoints {
                task_id: task.task_id.clone(),
                candidate_id: (*candidate_id).to_owned(),
            });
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

    if predictions.len() != tasks.len() * 3 {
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
        // Any remaining surplus is either an extra task response or a duplicate,
        // both of which are caught by the checks above. Keep this fail-closed.
        return Err(SetwiseAestheticError::EmptyPredictions);
    }

    let mut best_hits = 0usize;
    let mut best_worst_hits = 0usize;
    let mut best_pass_tasks = 0usize;
    let mut best_worst_pass_tasks = 0usize;
    let mut best_order_consistent_tasks = 0usize;
    let mut best_worst_order_consistent_tasks = 0usize;

    for task in tasks {
        let slots = predictions_by_task
            .get(task.task_id.as_str())
            .ok_or_else(|| SetwiseAestheticError::MissingPermutation {
                task_id: task.task_id.clone(),
                permutation_index: 0,
            })?;
        let mut task_best_all = true;
        let mut task_best_worst_all = true;
        let mut best_ids = Vec::with_capacity(3);
        let mut endpoint_pairs = Vec::with_capacity(3);
        let candidates: BTreeSet<&str> =
            task.candidate_ids.iter().map(String::as_str).collect();

        for permutation_index in 0..3 {
            let prediction = slots[permutation_index].ok_or_else(|| {
                SetwiseAestheticError::MissingPermutation {
                    task_id: task.task_id.clone(),
                    permutation_index: permutation_index as u8,
                }
            })?;

            validate_presentation(prediction, &candidates, task.candidate_ids.len())?;

            if !candidates.contains(prediction.predicted_best_id.as_str()) {
                return Err(SetwiseAestheticError::InvalidPredictedBest {
                    task_id: task.task_id.clone(),
                    candidate_id: prediction.predicted_best_id.clone(),
                });
            }
            if !candidates.contains(prediction.predicted_worst_id.as_str()) {
                return Err(SetwiseAestheticError::InvalidPredictedWorst {
                    task_id: task.task_id.clone(),
                    candidate_id: prediction.predicted_worst_id.clone(),
                });
            }
            if prediction.predicted_best_id == prediction.predicted_worst_id {
                return Err(SetwiseAestheticError::SamePredictedBestAndWorst {
                    task_id: task.task_id.clone(),
                    candidate_id: prediction.predicted_best_id.clone(),
                });
            }

            let best_hit = best_sets[task.task_id.as_str()]
                .contains(prediction.predicted_best_id.as_str());
            let worst_hit = worst_sets[task.task_id.as_str()]
                .contains(prediction.predicted_worst_id.as_str());
            best_hits += usize::from(best_hit);
            best_worst_hits += usize::from(best_hit && worst_hit);
            task_best_all &= best_hit;
            task_best_worst_all &= best_hit && worst_hit;
            best_ids.push(prediction.predicted_best_id.as_str());
            endpoint_pairs.push((
                prediction.predicted_best_id.as_str(),
                prediction.predicted_worst_id.as_str(),
            ));
        }

        best_pass_tasks += usize::from(task_best_all);
        best_worst_pass_tasks += usize::from(task_best_worst_all);
        best_order_consistent_tasks += usize::from(
            best_ids[0] == best_ids[1] && best_ids[1] == best_ids[2],
        );
        best_worst_order_consistent_tasks += usize::from(
            endpoint_pairs[0] == endpoint_pairs[1]
                && endpoint_pairs[1] == endpoint_pairs[2],
        );
    }

    let responses = tasks.len() * 3;
    let response_denominator = responses as f64;
    let task_denominator = tasks.len() as f64;
    Ok(SetwiseAestheticMetrics {
        tasks: tasks.len(),
        responses,
        best_ap_at_1: best_hits as f64 / response_denominator,
        best_pass_3: best_pass_tasks as f64 / task_denominator,
        best_worst_ap_at_1: best_worst_hits as f64 / response_denominator,
        best_worst_pass_3: best_worst_pass_tasks as f64 / task_denominator,
        best_choice_order_consistency: best_order_consistent_tasks as f64 / task_denominator,
        best_worst_order_consistency: best_worst_order_consistent_tasks as f64
            / task_denominator,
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

    if !seen.contains(prediction.predicted_best_id.as_str()) {
        return Err(SetwiseAestheticError::InvalidPredictedBest {
            task_id: prediction.task_id.clone(),
            candidate_id: prediction.predicted_best_id.clone(),
        });
    }
    if !seen.contains(prediction.predicted_worst_id.as_str()) {
        return Err(SetwiseAestheticError::InvalidPredictedWorst {
            task_id: prediction.task_id.clone(),
            candidate_id: prediction.predicted_worst_id.clone(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task() -> SetwiseAestheticTask {
        SetwiseAestheticTask {
            task_id: "landscape-01".to_owned(),
            candidate_ids: vec!["a".to_owned(), "b".to_owned(), "c".to_owned(), "d".to_owned()],
            accepted_best_ids: vec!["b".to_owned()],
            accepted_worst_ids: vec!["d".to_owned()],
        }
    }

    fn prediction(
        permutation_index: u8,
        shown: &[&str],
        best: &str,
        worst: &str,
    ) -> SetwiseAestheticPrediction {
        SetwiseAestheticPrediction {
            task_id: "landscape-01".to_owned(),
            permutation_index,
            shown_candidate_ids: shown.iter().map(|id| (*id).to_owned()).collect(),
            predicted_best_id: best.to_owned(),
            predicted_worst_id: worst.to_owned(),
        }
    }

    #[test]
    fn perfect_setwise_judgment_passes_every_permutation() {
        let tasks = vec![task()];
        let predictions = vec![
            prediction(0, &["a", "b", "c", "d"], "b", "d"),
            prediction(1, &["d", "c", "b", "a"], "b", "d"),
            prediction(2, &["c", "a", "d", "b"], "b", "d"),
        ];
        let metrics = score_setwise_aesthetics(&tasks, &predictions).unwrap();
        assert_eq!(metrics.best_ap_at_1, 1.0);
        assert_eq!(metrics.best_pass_3, 1.0);
        assert_eq!(metrics.best_worst_ap_at_1, 1.0);
        assert_eq!(metrics.best_worst_pass_3, 1.0);
        assert_eq!(metrics.best_choice_order_consistency, 1.0);
        assert_eq!(metrics.best_worst_order_consistency, 1.0);
    }

    #[test]
    fn detects_position_bias_under_shuffled_candidate_orders() {
        let tasks = vec![task()];
        let predictions = vec![
            prediction(0, &["a", "b", "c", "d"], "a", "d"),
            prediction(1, &["d", "c", "b", "a"], "d", "a"),
            prediction(2, &["c", "a", "d", "b"], "c", "b"),
        ];
        let metrics = score_setwise_aesthetics(&tasks, &predictions).unwrap();
        assert_eq!(metrics.best_ap_at_1, 0.0);
        assert_eq!(metrics.best_pass_3, 0.0);
        assert_eq!(metrics.best_choice_order_consistency, 0.0);
    }

    #[test]
    fn accepted_consensus_ties_are_not_collapsed_to_arbitrary_single_winner() {
        let mut tied = task();
        tied.accepted_best_ids = vec!["a".to_owned(), "b".to_owned()];
        tied.accepted_worst_ids = vec!["c".to_owned(), "d".to_owned()];
        let predictions = vec![
            prediction(0, &["a", "b", "c", "d"], "a", "d"),
            prediction(1, &["d", "c", "b", "a"], "b", "c"),
            prediction(2, &["c", "a", "d", "b"], "a", "d"),
        ];
        let metrics = score_setwise_aesthetics(&[tied], &predictions).unwrap();
        assert_eq!(metrics.best_pass_3, 1.0);
        assert_eq!(metrics.best_worst_pass_3, 1.0);
    }

    #[test]
    fn rejects_incomplete_permutation_coverage() {
        let error = score_setwise_aesthetics(
            &[task()],
            &[
                prediction(0, &["a", "b", "c", "d"], "b", "d"),
                prediction(1, &["d", "c", "b", "a"], "b", "d"),
            ],
        )
        .unwrap_err();
        assert!(matches!(error, SetwiseAestheticError::MissingPermutation { .. }));
    }

    #[test]
    fn rejects_duplicate_candidates_in_a_presentation() {
        let error = score_setwise_aesthetics(
            &[task()],
            &[
                prediction(0, &["a", "a", "c", "d"], "b", "d"),
                prediction(1, &["d", "c", "b", "a"], "b", "d"),
                prediction(2, &["c", "a", "d", "b"], "b", "d"),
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
        let mut invalid = task();
        invalid.accepted_worst_ids = vec!["b".to_owned()];
        let error = score_setwise_aesthetics(
            &[invalid],
            &[
                prediction(0, &["a", "b", "c", "d"], "b", "d"),
                prediction(1, &["d", "c", "b", "a"], "b", "d"),
                prediction(2, &["c", "a", "d", "b"], "b", "d"),
            ],
        )
        .unwrap_err();
        assert!(matches!(
            error,
            SetwiseAestheticError::OverlappingConsensusEndpoints { .. }
        ));
    }
}
