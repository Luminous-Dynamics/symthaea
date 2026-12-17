// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! Setwise comparative aesthetic evaluation.
//!
//! Supports Top-1 (select the best candidate) and Top-and-Bottom-1 (select
//! both extremes) over three independently randomized presentations. Each
//! response records the exact displayed order so position sensitivity can be
//! measured. Repeated orders are valid outcomes of randomization, especially
//! for two-candidate tasks.
//!
//! This is a model- and modality-independent evaluator primitive, not a VAB
//! dataset adapter or benchmark result. External comparisons require a pinned
//! dataset release and an exact matched protocol.

use std::collections::{HashMap, HashSet};
use std::fmt;

/// The setwise judgement requested for a task.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetwiseEvaluationMode {
    /// Select only the best candidate.
    Top1,
    /// Select both the best and worst candidates.
    TopAndBottom1,
}

/// Candidate set and accepted human-consensus endpoints for one task.
///
/// Multiple accepted IDs preserve consensus ties. Top1 tasks must leave
/// `accepted_worst_ids` empty; TopAndBottom1 tasks require disjoint non-empty
/// best and worst sets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetwiseAestheticTask {
    pub task_id: String,
    pub mode: SetwiseEvaluationMode,
    pub candidate_ids: Vec<String>,
    pub accepted_best_ids: Vec<String>,
    pub accepted_worst_ids: Vec<String>,
}

/// One model response to one randomized presentation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetwiseAestheticPrediction {
    pub task_id: String,
    /// Presentation index: exactly 0, 1, and 2 are required for each task.
    pub permutation_index: u8,
    /// Exact candidate order displayed to the model.
    pub shown_candidate_ids: Vec<String>,
    pub predicted_best_id: String,
    /// Required only for TopAndBottom1 tasks.
    pub predicted_worst_id: Option<String>,
}

/// Task-mode-specific scores. Top1 and TopAndBottom1 are never mixed into one
/// denominator, even when a caller evaluates both modes in one batch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SetwiseAestheticMetrics {
    pub tasks: usize,
    pub responses: usize,
    pub top1_tasks: usize,
    pub top1_responses: usize,
    /// Mean best-candidate accuracy for Top1 tasks (ap@1 analogue).
    pub top1_ap_at_1: Option<f64>,
    /// Fraction of Top1 tasks correct on all three presentations (pass^3 analogue).
    pub top1_pass_3: Option<f64>,
    /// Fraction of Top1 tasks with the same predicted best ID in all presentations.
    pub top1_order_consistency: Option<f64>,
    pub top_and_bottom_tasks: usize,
    pub top_and_bottom_responses: usize,
    /// Mean joint best-and-worst accuracy across TopAndBottom1 presentations.
    pub top_and_bottom_ap_at_1: Option<f64>,
    /// Fraction of TopAndBottom1 tasks with both endpoints correct all three times.
    pub top_and_bottom_pass_3: Option<f64>,
    /// Fraction with the same predicted endpoint pair in all presentations.
    pub top_and_bottom_order_consistency: Option<f64>,
}

/// Input errors fail closed. Responses are never silently dropped or repaired.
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
    ConsensusCandidateMissing { task_id: String, candidate_id: String, endpoint: &'static str },
    OverlappingConsensusEndpoints { task_id: String, candidate_id: String },
    UnknownTaskPrediction { task_id: String },
    DuplicatePermutation { task_id: String, permutation_index: u8 },
    MissingPermutation { task_id: String, permutation_index: u8 },
    InvalidPermutationIndex { task_id: String, permutation_index: u8 },
    WrongCandidateCount { task_id: String, permutation_index: u8, expected: usize, actual: usize },
    CandidateMissingFromPresentation { task_id: String, permutation_index: u8, candidate_id: String },
    UnexpectedCandidateInPresentation { task_id: String, permutation_index: u8, candidate_id: String },
    DuplicatePresentedCandidate { task_id: String, permutation_index: u8, candidate_id: String },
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
            Self::DuplicateCandidateId { task_id, candidate_id } => write!(f, "task {task_id} repeats candidate {candidate_id}"),
            Self::EmptyConsensus { task_id, endpoint } => write!(f, "task {task_id} has no accepted {endpoint} candidates"),
            Self::UnexpectedConsensus { task_id, endpoint } => write!(f, "Top1 task {task_id} must not supply {endpoint} consensus labels"),
            Self::ConsensusCandidateMissing { task_id, candidate_id, endpoint } => write!(f, "task {task_id} {endpoint} candidate {candidate_id} is not in the candidate set"),
            Self::OverlappingConsensusEndpoints { task_id, candidate_id } => write!(f, "task {task_id} marks {candidate_id} as both best and worst"),
            Self::UnknownTaskPrediction { task_id } => write!(f, "prediction references unknown task {task_id}"),
            Self::DuplicatePermutation { task_id, permutation_index } => write!(f, "task {task_id} repeats permutation {permutation_index}"),
            Self::MissingPermutation { task_id, permutation_index } => write!(f, "task {task_id} is missing permutation {permutation_index}"),
            Self::InvalidPermutationIndex { task_id, permutation_index } => write!(f, "task {task_id} has invalid permutation index {permutation_index}; expected 0, 1, or 2"),
            Self::WrongCandidateCount { task_id, permutation_index, expected, actual } => write!(f, "task {task_id} permutation {permutation_index} shows {actual} candidates; expected {expected}"),
            Self::CandidateMissingFromPresentation { task_id, permutation_index, candidate_id } => write!(f, "task {task_id} permutation {permutation_index} omits candidate {candidate_id}"),
            Self::UnexpectedCandidateInPresentation { task_id, permutation_index, candidate_id } => write!(f, "task {task_id} permutation {permutation_index} contains unknown candidate {candidate_id}"),
            Self::DuplicatePresentedCandidate { task_id, permutation_index, candidate_id } => write!(f, "task {task_id} permutation {permutation_index} repeats candidate {candidate_id}"),
            Self::InvalidPredictedBest { task_id, candidate_id } => write!(f, "task {task_id} predicts unavailable best candidate {candidate_id}"),
            Self::MissingPredictedWorst { task_id } => write!(f, "TopAndBottom1 task {task_id} is missing a worst-candidate prediction"),
            Self::UnexpectedPredictedWorst { task_id, candidate_id } => write!(f, "Top1 task {task_id} unexpectedly predicts worst candidate {candidate_id}"),
            Self::InvalidPredictedWorst { task_id, candidate_id } => write!(f, "task {task_id} predicts unavailable worst candidate {candidate_id}"),
            Self::SamePredictedBestAndWorst { task_id, candidate_id } => write!(f, "task {task_id} predicts {candidate_id} as both best and worst"),
        }
    }
}

impl std::error::Error for SetwiseAestheticError {}

/// Score three randomized presentations per task.
///
/// In Top1 mode, ap@1 is the mean best-choice accuracy and pass^3 requires all
/// three choices to be correct. In TopAndBottom1 mode, both endpoints must be
/// correct for a response to count toward joint ap@1, and all six endpoint
/// decisions across the three presentations must be correct for pass^3.
/// Membership in an accepted human-consensus set counts as correct.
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

    let mut task_by_id: HashMap<&str, &SetwiseAestheticTask> = HashMap::new();
    for (index, task) in tasks.iter().enumerate() {
        if task.task_id.trim().is_empty() {
            return Err(SetwiseAestheticError::EmptyTaskId { index });
        }
        if task_by_id.insert(task.task_id.as_str(), task).is_some() {
            return Err(SetwiseAestheticError::DuplicateTaskId { task_id: task.task_id.clone() });
        }
        if task.candidate_ids.len() < 2 {
            return Err(SetwiseAestheticError::TooFewCandidates { task_id: task.task_id.clone() });
        }

        let mut candidate_set = HashSet::new();
        for candidate_id in &task.candidate_ids {
            if candidate_id.trim().is_empty() {
                return Err(SetwiseAestheticError::EmptyCandidateId { task_id: task.task_id.clone() });
            }
            if !candidate_set.insert(candidate_id.as_str()) {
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
        for candidate_id in &task.accepted_best_ids {
            if !candidate_set.contains(candidate_id.as_str()) {
                return Err(SetwiseAestheticError::ConsensusCandidateMissing {
                    task_id: task.task_id.clone(),
                    candidate_id: candidate_id.clone(),
                    endpoint: "best",
                });
            }
        }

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
                let mut worst_set = HashSet::new();
                for candidate_id in &task.accepted_worst_ids {
                    if !candidate_set.contains(candidate_id.as_str()) {
                        return Err(SetwiseAestheticError::ConsensusCandidateMissing {
                            task_id: task.task_id.clone(),
                            candidate_id: candidate_id.clone(),
                            endpoint: "worst",
                        });
                    }
                    worst_set.insert(candidate_id.as_str());
                }
                if let Some(candidate_id) = task
                    .accepted_best_ids
                    .iter()
                    .find(|candidate_id| worst_set.contains(candidate_id.as_str()))
                {
                    return Err(SetwiseAestheticError::OverlappingConsensusEndpoints {
                        task_id: task.task_id.clone(),
                        candidate_id: candidate_id.clone(),
                    });
                }
            }
        }
    }

    let mut predictions_by_task: HashMap<&str, [Option<&SetwiseAestheticPrediction>; 3]> = HashMap::new();
    for prediction in predictions {
        if !task_by_id.contains_key(prediction.task_id.as_str()) {
            return Err(SetwiseAestheticError::UnknownTaskPrediction { task_id: prediction.task_id.clone() });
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
            if slots.and_then(|items| items[permutation_index]).is_none() {
                return Err(SetwiseAestheticError::MissingPermutation {
                    task_id: task.task_id.clone(),
                    permutation_index: permutation_index as u8,
                });
            }
        }
    }

    let mut top1_tasks = 0usize;
    let mut top1_responses = 0usize;
    let mut top1_hits = 0usize;
    let mut top1_pass_tasks = 0usize;
    let mut top1_order_consistent_tasks = 0usize;
    let mut tb_tasks = 0usize;
    let mut tb_responses = 0usize;
    let mut tb_joint_hits = 0usize;
    let mut tb_pass_tasks = 0usize;
    let mut tb_order_consistent_tasks = 0usize;

    for task in tasks {
        let slots = predictions_by_task
            .get(task.task_id.as_str())
            .ok_or_else(|| SetwiseAestheticError::MissingPermutation {
                task_id: task.task_id.clone(),
                permutation_index: 0,
            })?;
        let candidate_set: HashSet<&str> =
            task.candidate_ids.iter().map(String::as_str).collect();
        let accepted_best: HashSet<&str> =
            task.accepted_best_ids.iter().map(String::as_str).collect();
        let accepted_worst: HashSet<&str> =
            task.accepted_worst_ids.iter().map(String::as_str).collect();
        let mut best_correct_all = true;
        let mut best_predictions = Vec::with_capacity(3);
        let mut endpoint_predictions = Vec::with_capacity(3);
        let mut endpoints_correct_all = true;

        for permutation_index in 0..3 {
            let prediction = slots[permutation_index].ok_or_else(|| {
                SetwiseAestheticError::MissingPermutation {
                    task_id: task.task_id.clone(),
                    permutation_index: permutation_index as u8,
                }
            })?;
            validate_presentation(prediction, &candidate_set, task.candidate_ids.len())?;

            if !candidate_set.contains(prediction.predicted_best_id.as_str()) {
                return Err(SetwiseAestheticError::InvalidPredictedBest {
                    task_id: task.task_id.clone(),
                    candidate_id: prediction.predicted_best_id.clone(),
                });
            }
            let best_hit = accepted_best.contains(prediction.predicted_best_id.as_str());
            best_predictions.push(prediction.predicted_best_id.as_str());

            match task.mode {
                SetwiseEvaluationMode::Top1 => {
                    if let Some(worst_id) = &prediction.predicted_worst_id {
                        return Err(SetwiseAestheticError::UnexpectedPredictedWorst {
                            task_id: task.task_id.clone(),
                            candidate_id: worst_id.clone(),
                        });
                    }
                    top1_responses += 1;
                    if best_hit {
                        top1_hits += 1;
                    }
                    best_correct_all &= best_hit;
                }
                SetwiseEvaluationMode::TopAndBottom1 => {
                    let worst_id = prediction.predicted_worst_id.as_ref().ok_or_else(|| {
                        SetwiseAestheticError::MissingPredictedWorst {
                            task_id: task.task_id.clone(),
                        }
                    })?;
                    if !candidate_set.contains(worst_id.as_str()) {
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
                    let worst_hit = accepted_worst.contains(worst_id.as_str());
                    tb_responses += 1;
                    if best_hit && worst_hit {
                        tb_joint_hits += 1;
                    }
                    endpoints_correct_all &= best_hit && worst_hit;
                    endpoint_predictions.push((
                        prediction.predicted_best_id.as_str(),
                        worst_id.as_str(),
                    ));
                }
            }
        }

        match task.mode {
            SetwiseEvaluationMode::Top1 => {
                top1_tasks += 1;
                if best_correct_all {
                    top1_pass_tasks += 1;
                }
                if best_predictions[0] == best_predictions[1]
                    && best_predictions[1] == best_predictions[2]
                {
                    top1_order_consistent_tasks += 1;
                }
            }
            SetwiseEvaluationMode::TopAndBottom1 => {
                tb_tasks += 1;
                if endpoints_correct_all {
                    tb_pass_tasks += 1;
                }
                if endpoint_predictions[0] == endpoint_predictions[1]
                    && endpoint_predictions[1] == endpoint_predictions[2]
                {
                    tb_order_consistent_tasks += 1;
                }
            }
        }
    }

    let responses = predictions.len();
    Ok(SetwiseAestheticMetrics {
        tasks: tasks.len(),
        responses,
        top1_tasks,
        top1_responses,
        top1_ap_at_1: if top1_responses > 0 {
            Some(top1_hits as f64 / top1_responses as f64)
        } else {
            None
        },
        top1_pass_3: if top1_tasks > 0 {
            Some(top1_pass_tasks as f64 / top1_tasks as f64)
        } else {
            None
        },
        top1_order_consistency: if top1_tasks > 0 {
            Some(top1_order_consistent_tasks as f64 / top1_tasks as f64)
        } else {
            None
        },
        top_and_bottom_tasks: tb_tasks,
        top_and_bottom_responses: tb_responses,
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
    candidate_set: &HashSet<&str>,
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
    let mut seen = HashSet::new();
    for candidate_id in &prediction.shown_candidate_ids {
        if !seen.insert(candidate_id.as_str()) {
            return Err(SetwiseAestheticError::DuplicatePresentedCandidate {
                task_id: prediction.task_id.clone(),
                permutation_index: prediction.permutation_index,
                candidate_id: candidate_id.clone(),
            });
        }
        if !candidate_set.contains(candidate_id.as_str()) {
            return Err(SetwiseAestheticError::UnexpectedCandidateInPresentation {
                task_id: prediction.task_id.clone(),
                permutation_index: prediction.permutation_index,
                candidate_id: candidate_id.clone(),
            });
        }
    }
    for candidate_id in candidate_set {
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

    fn prediction(index: u8, shown: &[&str], best: &str, worst: Option<&str>) -> SetwiseAestheticPrediction {
        SetwiseAestheticPrediction {
            task_id: "landscape-01".to_owned(),
            permutation_index: index,
            shown_candidate_ids: shown.iter().map(|id| (*id).to_owned()).collect(),
            predicted_best_id: best.to_owned(),
            predicted_worst_id: worst.map(str::to_owned),
        }
    }

    #[test]
    fn top1_protocol_scores_best_choice_over_three_presentations() {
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
        assert_eq!(metrics.top1_ap_at_1, Some(1.0));
        assert_eq!(metrics.top1_pass_3, Some(1.0));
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
        assert_eq!(metrics.top1_tasks, 0);
        assert_eq!(metrics.top1_ap_at_1, None);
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
        assert_eq!(metrics.top_and_bottom_ap_at_1, Some(0.0));
        assert_eq!(metrics.top_and_bottom_pass_3, Some(0.0));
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
        assert_eq!(metrics.top_and_bottom_pass_3, Some(1.0));
    }

    #[test]
    fn accepts_repeated_order_when_randomization_repeats_by_chance() {
        let predictions = vec![
            prediction(0, &["a", "b", "c", "d"], "b", None),
            prediction(1, &["a", "b", "c", "d"], "b", None),
            prediction(2, &["c", "a", "d", "b"], "b", None),
        ];
        let metrics = score_setwise_aesthetics(
            &[task(SetwiseEvaluationMode::Top1)],
            &predictions,
        )
        .unwrap();
        assert_eq!(metrics.top1_ap_at_1, Some(1.0));
        assert_eq!(metrics.top1_pass_3, Some(1.0));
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
        assert!(matches!(error, SetwiseAestheticError::DuplicatePresentedCandidate { .. }));
    }

    #[test]
    fn rejects_best_and_worst_overlap_in_consensus() {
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
