// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! Setwise comparative aesthetic evaluation.
//!
//! Supports pick-best (Top1), pick-worst (Bottom1), and pick-best-and-worst
//! task modes over three independently randomized presentations. The exact
//! displayed order is retained so position sensitivity can be measured.
//! Repeated orders are valid randomization outcomes, especially for two-item
//! tasks. Multiple accepted IDs preserve genuine consensus ties.
//!
//! This is a model- and modality-independent evaluator primitive, not a VAB
//! data adapter or benchmark result. External comparison requires a pinned
//! release and exact matched prompt, permutation, and scoring protocol.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::io::Read;

/// Setwise judgement requested by one task.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetwiseEvaluationMode {
    /// Select only the best candidate.
    Top1,
    /// Select only the worst candidate.
    Bottom1,
    /// Select both the best and worst candidates.
    TopAndBottom1,
}

/// Candidate set and accepted human-consensus endpoints.
///
/// Multiple accepted IDs preserve ties. Top1 tasks require only best labels;
/// Bottom1 tasks require only worst labels; TopAndBottom1 requires disjoint,
/// non-empty best and worst consensus sets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetwiseAestheticTask {
    pub task_id: String,
    pub mode: SetwiseEvaluationMode,
    pub candidate_ids: Vec<String>,
    pub accepted_best_ids: Vec<String>,
    pub accepted_worst_ids: Vec<String>,
}

/// Explicit column mapping for a normalized long-form setwise CSV file.
///
/// One row represents one candidate in one task. `candidate_order` is a
/// zero-based canonical candidate index; `accepted_best` and
/// `accepted_worst` are strict true/false consensus-membership fields.
/// Domain-specific metadata can remain in a sidecar manifest keyed by task ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetwiseCsvColumns {
    pub task_id: String,
    pub mode: String,
    pub candidate_id: String,
    pub candidate_order: String,
    pub accepted_best: String,
    pub accepted_worst: String,
}

#[derive(Debug, Clone)]
struct SetwiseCsvCandidate {
    order: usize,
    candidate_id: String,
    accepted_best: bool,
    accepted_worst: bool,
}

#[derive(Debug, Clone)]
struct SetwiseCsvTask {
    mode: SetwiseEvaluationMode,
    candidates: Vec<SetwiseCsvCandidate>,
}

fn required_csv_field<'a>(
    record: &'a csv::StringRecord,
    index: usize,
    name: &str,
    row: usize,
) -> Result<&'a str, SetwiseAestheticError> {
    record
        .get(index)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| SetwiseAestheticError::EmptyCsvField {
            row,
            column: name.to_owned(),
        })
}

/// Read a normalized long-form candidate table into setwise task records.
///
/// The VAB/benchmark-specific upstream adapter is responsible for converting
/// a pinned source release into this stable interchange shape. This loader
/// deliberately does not guess field names, mode labels, candidate order, or
/// boolean encodings. It enforces the caller's candidate-count range (e.g.
/// 2..=6 for VAB) and rejects inconsistent task metadata.
pub fn load_setwise_aesthetic_tasks_csv<R: Read>(
    reader: R,
    columns: &SetwiseCsvColumns,
    min_candidates: usize,
    max_candidates: usize,
) -> Result<Vec<SetwiseAestheticTask>, SetwiseAestheticError> {
    if min_candidates < 2 || max_candidates < min_candidates {
        return Err(SetwiseAestheticError::InvalidCandidateCountRange {
            min_candidates,
            max_candidates,
        });
    }
    let names = [
        columns.task_id.as_str(),
        columns.mode.as_str(),
        columns.candidate_id.as_str(),
        columns.candidate_order.as_str(),
        columns.accepted_best.as_str(),
        columns.accepted_worst.as_str(),
    ];
    let unique_names: HashSet<&str> = names.into_iter().collect();
    if unique_names.len() != names.len() || names.iter().any(|name| name.trim().is_empty()) {
        return Err(SetwiseAestheticError::DuplicateCsvColumnSelection);
    }

    let mut csv_reader = csv::ReaderBuilder::new()
        .has_headers(true)
        .flexible(false)
        .from_reader(reader);
    let headers = csv_reader
        .headers()
        .map_err(|error| SetwiseAestheticError::Csv(error.to_string()))?
        .clone();
    let find_column = |name: &str| {
        headers
            .iter()
            .position(|header| header == name)
            .ok_or_else(|| SetwiseAestheticError::MissingCsvColumn {
                column: name.to_owned(),
            })
    };
    let task_index = find_column(&columns.task_id)?;
    let mode_index = find_column(&columns.mode)?;
    let candidate_index = find_column(&columns.candidate_id)?;
    let order_index = find_column(&columns.candidate_order)?;
    let best_index = find_column(&columns.accepted_best)?;
    let worst_index = find_column(&columns.accepted_worst)?;

    let mut task_order = Vec::<String>::new();
    let mut grouped = HashMap::<String, SetwiseCsvTask>::new();
    for (record_index, record) in csv_reader.records().enumerate() {
        let row = record_index + 2;
        let record = record.map_err(|error| SetwiseAestheticError::Csv(error.to_string()))?;
        let task_id = required_csv_field(&record, task_index, &columns.task_id, row)?.to_owned();
        let mode_raw = required_csv_field(&record, mode_index, &columns.mode, row)?;
        let mode = match mode_raw {
            "top1" | "pick_best" => SetwiseEvaluationMode::Top1,
            "bottom1" | "pick_worst" => SetwiseEvaluationMode::Bottom1,
            "top_and_bottom1" | "pick_best_and_worst" => SetwiseEvaluationMode::TopAndBottom1,
            value => {
                return Err(SetwiseAestheticError::InvalidTaskMode {
                    row,
                    task_id,
                    value: value.to_owned(),
                });
            }
        };
        let candidate_id =
            required_csv_field(&record, candidate_index, &columns.candidate_id, row)?.to_owned();
        let order_raw = required_csv_field(&record, order_index, &columns.candidate_order, row)?;
        let order = order_raw.parse::<usize>().map_err(|_| {
            SetwiseAestheticError::InvalidCandidateOrder {
                row,
                value: order_raw.to_owned(),
            }
        })?;
        let parse_bool = |index: usize, name: &str| -> Result<bool, SetwiseAestheticError> {
            match required_csv_field(&record, index, name, row)? {
                "true" | "1" => Ok(true),
                "false" | "0" => Ok(false),
                value => Err(SetwiseAestheticError::InvalidCsvBoolean {
                    row,
                    column: name.to_owned(),
                    value: value.to_owned(),
                }),
            }
        };
        let accepted_best = parse_bool(best_index, &columns.accepted_best)?;
        let accepted_worst = parse_bool(worst_index, &columns.accepted_worst)?;

        if !grouped.contains_key(&task_id) {
            task_order.push(task_id.clone());
            grouped.insert(
                task_id.clone(),
                SetwiseCsvTask {
                    mode,
                    candidates: Vec::new(),
                },
            );
        }
        let task = grouped
            .get_mut(&task_id)
            .expect("task was inserted in the previous branch");
        if task.mode != mode {
            return Err(SetwiseAestheticError::InconsistentTaskMode { task_id });
        }
        if task
            .candidates
            .iter()
            .any(|candidate| candidate.order == order)
        {
            return Err(SetwiseAestheticError::DuplicateCandidateOrder { task_id, order });
        }
        if task
            .candidates
            .iter()
            .any(|candidate| candidate.candidate_id == candidate_id)
        {
            return Err(SetwiseAestheticError::DuplicateCandidateId {
                task_id,
                candidate_id,
            });
        }
        task.candidates.push(SetwiseCsvCandidate {
            order,
            candidate_id,
            accepted_best,
            accepted_worst,
        });
    }

    if task_order.is_empty() {
        return Err(SetwiseAestheticError::EmptyTasks);
    }

    let mut tasks = Vec::with_capacity(task_order.len());
    for task_id in task_order {
        let mut row = grouped
            .remove(&task_id)
            .expect("task order only contains initialized tasks");
        let candidate_count = row.candidates.len();
        if candidate_count < min_candidates || candidate_count > max_candidates {
            return Err(SetwiseAestheticError::CandidateCountOutOfRange {
                task_id,
                candidate_count,
                min_candidates,
                max_candidates,
            });
        }
        row.candidates.sort_by_key(|candidate| candidate.order);
        for (expected_order, candidate) in row.candidates.iter().enumerate() {
            if candidate.order != expected_order {
                return Err(SetwiseAestheticError::NonContiguousCandidateOrder {
                    task_id,
                    expected_order,
                    actual_order: candidate.order,
                });
            }
        }
        let candidate_ids: Vec<String> = row
            .candidates
            .iter()
            .map(|candidate| candidate.candidate_id.clone())
            .collect();
        let accepted_best_ids: Vec<String> = row
            .candidates
            .iter()
            .filter(|candidate| candidate.accepted_best)
            .map(|candidate| candidate.candidate_id.clone())
            .collect();
        let accepted_worst_ids: Vec<String> = row
            .candidates
            .iter()
            .filter(|candidate| candidate.accepted_worst)
            .map(|candidate| candidate.candidate_id.clone())
            .collect();
        let task = SetwiseAestheticTask {
            task_id: task_id.clone(),
            mode: row.mode,
            candidate_ids,
            accepted_best_ids,
            accepted_worst_ids,
        };
        let candidate_set: HashSet<&str> = task.candidate_ids.iter().map(String::as_str).collect();
        let require_best = matches!(
            task.mode,
            SetwiseEvaluationMode::Top1 | SetwiseEvaluationMode::TopAndBottom1
        );
        let require_worst = matches!(
            task.mode,
            SetwiseEvaluationMode::Bottom1 | SetwiseEvaluationMode::TopAndBottom1
        );
        validate_consensus_ids(&task, &candidate_set, require_best, require_worst)?;
        tasks.push(task);
    }
    Ok(tasks)
}

/// One model response to one randomized presentation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetwiseAestheticPrediction {
    pub task_id: String,
    /// Presentation index: exactly 0, 1, and 2 are required per task.
    pub permutation_index: u8,
    /// Exact candidate order displayed to the model.
    pub shown_candidate_ids: Vec<String>,
    /// Required for Top1 and TopAndBottom1.
    pub predicted_best_id: Option<String>,
    /// Required for Bottom1 and TopAndBottom1.
    pub predicted_worst_id: Option<String>,
}

/// Task-mode-specific scores. Different modes never share a denominator.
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
    pub bottom1_tasks: usize,
    pub bottom1_responses: usize,
    /// Mean worst-candidate accuracy for Bottom1 tasks.
    pub bottom1_ap_at_1: Option<f64>,
    /// Fraction of Bottom1 tasks correct on all three presentations.
    pub bottom1_pass_3: Option<f64>,
    /// Fraction of Bottom1 tasks with the same predicted worst ID in all presentations.
    pub bottom1_order_consistency: Option<f64>,
    pub top_and_bottom_tasks: usize,
    pub top_and_bottom_responses: usize,
    /// Mean joint best-and-worst accuracy for TopAndBottom1 tasks.
    pub top_and_bottom_ap_at_1: Option<f64>,
    /// Fraction of TopAndBottom1 tasks with both endpoints correct all three times.
    pub top_and_bottom_pass_3: Option<f64>,
    /// Fraction with the same predicted endpoint pair in all presentations.
    pub top_and_bottom_order_consistency: Option<f64>,
    /// Mean normalized display position of predicted best minus 0.5.
    /// Zero is position-neutral; negative values indicate earlier-position bias.
    pub top1_best_position_bias: Option<f64>,
    /// Mean normalized display position of predicted worst minus 0.5.
    /// Zero is position-neutral; positive values indicate later-position bias.
    pub bottom1_worst_position_bias: Option<f64>,
    /// Best-endpoint position bias for TopAndBottom1 tasks.
    pub top_and_bottom_best_position_bias: Option<f64>,
    /// Worst-endpoint position bias for TopAndBottom1 tasks.
    pub top_and_bottom_worst_position_bias: Option<f64>,
}

/// Invalid inputs fail closed; predictions are never silently dropped/repaired.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SetwiseAestheticError {
    EmptyTasks,
    EmptyPredictions,
    EmptyTaskId {
        index: usize,
    },
    DuplicateTaskId {
        task_id: String,
    },
    TooFewCandidates {
        task_id: String,
    },
    EmptyCandidateId {
        task_id: String,
    },
    DuplicateCandidateId {
        task_id: String,
        candidate_id: String,
    },
    EmptyConsensus {
        task_id: String,
        endpoint: &'static str,
    },
    UnexpectedConsensus {
        task_id: String,
        endpoint: &'static str,
    },
    ConsensusCandidateMissing {
        task_id: String,
        candidate_id: String,
        endpoint: &'static str,
    },
    OverlappingConsensusEndpoints {
        task_id: String,
        candidate_id: String,
    },
    DuplicateConsensusCandidate {
        task_id: String,
        candidate_id: String,
        endpoint: &'static str,
    },
    UnknownTaskPrediction {
        task_id: String,
    },
    DuplicatePermutation {
        task_id: String,
        permutation_index: u8,
    },
    MissingPermutation {
        task_id: String,
        permutation_index: u8,
    },
    InvalidPermutationIndex {
        task_id: String,
        permutation_index: u8,
    },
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
    MissingPredictedBest {
        task_id: String,
    },
    MissingPredictedWorst {
        task_id: String,
    },
    UnexpectedPredictedBest {
        task_id: String,
        candidate_id: String,
    },
    UnexpectedPredictedWorst {
        task_id: String,
        candidate_id: String,
    },
    InvalidPredictedBest {
        task_id: String,
        candidate_id: String,
    },
    InvalidPredictedWorst {
        task_id: String,
        candidate_id: String,
    },
    SamePredictedBestAndWorst {
        task_id: String,
        candidate_id: String,
    },
    Csv(String),
    DuplicateCsvColumnSelection,
    MissingCsvColumn {
        column: String,
    },
    EmptyCsvField {
        row: usize,
        column: String,
    },
    InvalidTaskMode {
        row: usize,
        task_id: String,
        value: String,
    },
    InvalidCsvBoolean {
        row: usize,
        column: String,
        value: String,
    },
    InvalidCandidateOrder {
        row: usize,
        value: String,
    },
    InconsistentTaskMode {
        task_id: String,
    },
    DuplicateCandidateOrder {
        task_id: String,
        order: usize,
    },
    CandidateCountOutOfRange {
        task_id: String,
        candidate_count: usize,
        min_candidates: usize,
        max_candidates: usize,
    },
    NonContiguousCandidateOrder {
        task_id: String,
        expected_order: usize,
        actual_order: usize,
    },
    InvalidCandidateCountRange {
        min_candidates: usize,
        max_candidates: usize,
    },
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
            Self::DuplicateCandidateId {
                task_id,
                candidate_id,
            } => write!(f, "task {task_id} repeats candidate {candidate_id}"),
            Self::EmptyConsensus { task_id, endpoint } => {
                write!(f, "task {task_id} has no accepted {endpoint} candidates")
            }
            Self::UnexpectedConsensus { task_id, endpoint } => write!(
                f,
                "task {task_id} supplies {endpoint} labels that are not used by its task mode"
            ),
            Self::ConsensusCandidateMissing {
                task_id,
                candidate_id,
                endpoint,
            } => write!(
                f,
                "task {task_id} {endpoint} candidate {candidate_id} is not in the candidate set"
            ),
            Self::OverlappingConsensusEndpoints {
                task_id,
                candidate_id,
            } => write!(
                f,
                "task {task_id} marks {candidate_id} as both best and worst"
            ),
            Self::DuplicateConsensusCandidate {
                task_id,
                candidate_id,
                endpoint,
            } => write!(
                f,
                "task {task_id} repeats consensus candidate {candidate_id} in {endpoint} labels"
            ),
            Self::UnknownTaskPrediction { task_id } => {
                write!(f, "prediction references unknown task {task_id}")
            }
            Self::DuplicatePermutation {
                task_id,
                permutation_index,
            } => write!(f, "task {task_id} repeats permutation {permutation_index}"),
            Self::MissingPermutation {
                task_id,
                permutation_index,
            } => write!(
                f,
                "task {task_id} is missing permutation {permutation_index}"
            ),
            Self::InvalidPermutationIndex {
                task_id,
                permutation_index,
            } => write!(
                f,
                "task {task_id} has invalid permutation index {permutation_index}; expected 0, 1, or 2"
            ),
            Self::WrongCandidateCount {
                task_id,
                permutation_index,
                expected,
                actual,
            } => write!(
                f,
                "task {task_id} permutation {permutation_index} shows {actual} candidates; expected {expected}"
            ),
            Self::CandidateMissingFromPresentation {
                task_id,
                permutation_index,
                candidate_id,
            } => write!(
                f,
                "task {task_id} permutation {permutation_index} omits candidate {candidate_id}"
            ),
            Self::UnexpectedCandidateInPresentation {
                task_id,
                permutation_index,
                candidate_id,
            } => write!(
                f,
                "task {task_id} permutation {permutation_index} contains unknown candidate {candidate_id}"
            ),
            Self::DuplicatePresentedCandidate {
                task_id,
                permutation_index,
                candidate_id,
            } => write!(
                f,
                "task {task_id} permutation {permutation_index} repeats candidate {candidate_id}"
            ),
            Self::MissingPredictedBest { task_id } => {
                write!(f, "task {task_id} is missing its best-candidate prediction")
            }
            Self::MissingPredictedWorst { task_id } => write!(
                f,
                "task {task_id} is missing its worst-candidate prediction"
            ),
            Self::UnexpectedPredictedBest {
                task_id,
                candidate_id,
            } => write!(
                f,
                "task {task_id} unexpectedly predicts a best candidate {candidate_id}"
            ),
            Self::UnexpectedPredictedWorst {
                task_id,
                candidate_id,
            } => write!(
                f,
                "task {task_id} unexpectedly predicts a worst candidate {candidate_id}"
            ),
            Self::InvalidPredictedBest {
                task_id,
                candidate_id,
            } => write!(
                f,
                "task {task_id} predicts unavailable best candidate {candidate_id}"
            ),
            Self::InvalidPredictedWorst {
                task_id,
                candidate_id,
            } => write!(
                f,
                "task {task_id} predicts unavailable worst candidate {candidate_id}"
            ),
            Self::SamePredictedBestAndWorst {
                task_id,
                candidate_id,
            } => write!(
                f,
                "task {task_id} predicts {candidate_id} as both best and worst"
            ),
            Self::Csv(message) => write!(f, "setwise CSV parsing failed: {message}"),
            Self::DuplicateCsvColumnSelection => {
                write!(f, "setwise CSV column names must be non-empty and distinct")
            }
            Self::MissingCsvColumn { column } => {
                write!(f, "setwise CSV is missing required column {column}")
            }
            Self::EmptyCsvField { row, column } => write!(
                f,
                "setwise CSV row {row} has an empty required field {column}"
            ),
            Self::InvalidTaskMode {
                row,
                task_id,
                value,
            } => write!(
                f,
                "setwise CSV row {row} has invalid mode {value} for task {task_id}"
            ),
            Self::InvalidCsvBoolean { row, column, value } => write!(
                f,
                "setwise CSV row {row} has invalid boolean {value} in {column}; expected true/false/1/0"
            ),
            Self::InvalidCandidateOrder { row, value } => write!(
                f,
                "setwise CSV row {row} has invalid candidate order {value}"
            ),
            Self::InconsistentTaskMode { task_id } => {
                write!(f, "setwise CSV task {task_id} mixes task modes")
            }
            Self::DuplicateCandidateOrder { task_id, order } => write!(
                f,
                "setwise CSV task {task_id} repeats candidate order {order}"
            ),
            Self::CandidateCountOutOfRange {
                task_id,
                candidate_count,
                min_candidates,
                max_candidates,
            } => write!(
                f,
                "setwise CSV task {task_id} has {candidate_count} candidates; expected {min_candidates}..={max_candidates}"
            ),
            Self::NonContiguousCandidateOrder {
                task_id,
                expected_order,
                actual_order,
            } => write!(
                f,
                "setwise CSV task {task_id} candidate order is non-contiguous: expected {expected_order}, got {actual_order}"
            ),
            Self::InvalidCandidateCountRange {
                min_candidates,
                max_candidates,
            } => write!(
                f,
                "candidate count range must satisfy 2 <= min <= max, got {min_candidates}..={max_candidates}"
            ),
        }
    }
}

impl std::error::Error for SetwiseAestheticError {}

/// Score three randomized presentations per task.
///
/// Top1, Bottom1 and TopAndBottom1 produce distinct estimates and denominators.
/// In each mode, `ap@1` is mean accuracy across the three responses and
/// `pass^3` requires every relevant decision for a task to be correct in all
/// three presentations. Consensus ties count as correct if the prediction is
/// a member of the accepted ID set.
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
            return Err(SetwiseAestheticError::DuplicateTaskId {
                task_id: task.task_id.clone(),
            });
        }
        if task.candidate_ids.len() < 2 {
            return Err(SetwiseAestheticError::TooFewCandidates {
                task_id: task.task_id.clone(),
            });
        }

        let mut candidate_set = HashSet::new();
        for candidate_id in &task.candidate_ids {
            if candidate_id.trim().is_empty() {
                return Err(SetwiseAestheticError::EmptyCandidateId {
                    task_id: task.task_id.clone(),
                });
            }
            if !candidate_set.insert(candidate_id.as_str()) {
                return Err(SetwiseAestheticError::DuplicateCandidateId {
                    task_id: task.task_id.clone(),
                    candidate_id: candidate_id.clone(),
                });
            }
        }

        let require_best = matches!(
            task.mode,
            SetwiseEvaluationMode::Top1 | SetwiseEvaluationMode::TopAndBottom1
        );
        let require_worst = matches!(
            task.mode,
            SetwiseEvaluationMode::Bottom1 | SetwiseEvaluationMode::TopAndBottom1
        );
        validate_consensus_ids(task, &candidate_set, require_best, require_worst)?;
    }

    let mut predictions_by_task: HashMap<&str, [Option<&SetwiseAestheticPrediction>; 3]> =
        HashMap::new();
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
    let mut top1_consistent_tasks = 0usize;
    let mut top1_position_bias_sum = 0.0;
    let mut bottom1_tasks = 0usize;
    let mut bottom1_responses = 0usize;
    let mut bottom1_hits = 0usize;
    let mut bottom1_pass_tasks = 0usize;
    let mut bottom1_consistent_tasks = 0usize;
    let mut bottom1_position_bias_sum = 0.0;
    let mut tb_tasks = 0usize;
    let mut tb_responses = 0usize;
    let mut tb_joint_hits = 0usize;
    let mut tb_pass_tasks = 0usize;
    let mut tb_consistent_tasks = 0usize;
    let mut tb_best_position_bias_sum = 0.0;
    let mut tb_worst_position_bias_sum = 0.0;

    for task in tasks {
        let slots = predictions_by_task
            .get(task.task_id.as_str())
            .ok_or_else(|| SetwiseAestheticError::MissingPermutation {
                task_id: task.task_id.clone(),
                permutation_index: 0,
            })?;
        let candidate_set: HashSet<&str> = task.candidate_ids.iter().map(String::as_str).collect();
        let accepted_best: HashSet<&str> =
            task.accepted_best_ids.iter().map(String::as_str).collect();
        let accepted_worst: HashSet<&str> =
            task.accepted_worst_ids.iter().map(String::as_str).collect();
        let mut chosen_ids = Vec::with_capacity(3);
        let mut endpoint_pairs = Vec::with_capacity(3);
        let mut correct_all = true;

        for permutation_index in 0..3 {
            let prediction = slots[permutation_index].ok_or_else(|| {
                SetwiseAestheticError::MissingPermutation {
                    task_id: task.task_id.clone(),
                    permutation_index: permutation_index as u8,
                }
            })?;
            validate_presentation(prediction, &candidate_set, task.candidate_ids.len())?;

            match task.mode {
                SetwiseEvaluationMode::Top1 => {
                    let best = prediction.predicted_best_id.as_ref().ok_or_else(|| {
                        SetwiseAestheticError::MissingPredictedBest {
                            task_id: task.task_id.clone(),
                        }
                    })?;
                    if prediction.predicted_worst_id.is_some() {
                        return Err(SetwiseAestheticError::UnexpectedPredictedWorst {
                            task_id: task.task_id.clone(),
                            candidate_id: prediction.predicted_worst_id.clone().unwrap_or_default(),
                        });
                    }
                    if !candidate_set.contains(best.as_str()) {
                        return Err(SetwiseAestheticError::InvalidPredictedBest {
                            task_id: task.task_id.clone(),
                            candidate_id: best.clone(),
                        });
                    }
                    let hit = accepted_best.contains(best.as_str());
                    top1_position_bias_sum += normalized_display_position_bias(
                        best,
                        &prediction.shown_candidate_ids,
                        &task.task_id,
                        prediction.permutation_index,
                    )?;
                    top1_responses += 1;
                    if hit {
                        top1_hits += 1;
                    }
                    correct_all &= hit;
                    chosen_ids.push(best.as_str());
                }
                SetwiseEvaluationMode::Bottom1 => {
                    if prediction.predicted_best_id.is_some() {
                        return Err(SetwiseAestheticError::UnexpectedPredictedBest {
                            task_id: task.task_id.clone(),
                            candidate_id: prediction.predicted_best_id.clone().unwrap_or_default(),
                        });
                    }
                    let worst = prediction.predicted_worst_id.as_ref().ok_or_else(|| {
                        SetwiseAestheticError::MissingPredictedWorst {
                            task_id: task.task_id.clone(),
                        }
                    })?;
                    if !candidate_set.contains(worst.as_str()) {
                        return Err(SetwiseAestheticError::InvalidPredictedWorst {
                            task_id: task.task_id.clone(),
                            candidate_id: worst.clone(),
                        });
                    }
                    let hit = accepted_worst.contains(worst.as_str());
                    bottom1_position_bias_sum += normalized_display_position_bias(
                        worst,
                        &prediction.shown_candidate_ids,
                        &task.task_id,
                        prediction.permutation_index,
                    )?;
                    bottom1_responses += 1;
                    if hit {
                        bottom1_hits += 1;
                    }
                    correct_all &= hit;
                    chosen_ids.push(worst.as_str());
                }
                SetwiseEvaluationMode::TopAndBottom1 => {
                    let best = prediction.predicted_best_id.as_ref().ok_or_else(|| {
                        SetwiseAestheticError::MissingPredictedBest {
                            task_id: task.task_id.clone(),
                        }
                    })?;
                    let worst = prediction.predicted_worst_id.as_ref().ok_or_else(|| {
                        SetwiseAestheticError::MissingPredictedWorst {
                            task_id: task.task_id.clone(),
                        }
                    })?;
                    if !candidate_set.contains(best.as_str()) {
                        return Err(SetwiseAestheticError::InvalidPredictedBest {
                            task_id: task.task_id.clone(),
                            candidate_id: best.clone(),
                        });
                    }
                    if !candidate_set.contains(worst.as_str()) {
                        return Err(SetwiseAestheticError::InvalidPredictedWorst {
                            task_id: task.task_id.clone(),
                            candidate_id: worst.clone(),
                        });
                    }
                    if best == worst {
                        return Err(SetwiseAestheticError::SamePredictedBestAndWorst {
                            task_id: task.task_id.clone(),
                            candidate_id: best.clone(),
                        });
                    }
                    let joint_hit = accepted_best.contains(best.as_str())
                        && accepted_worst.contains(worst.as_str());
                    tb_best_position_bias_sum += normalized_display_position_bias(
                        best,
                        &prediction.shown_candidate_ids,
                        &task.task_id,
                        prediction.permutation_index,
                    )?;
                    tb_worst_position_bias_sum += normalized_display_position_bias(
                        worst,
                        &prediction.shown_candidate_ids,
                        &task.task_id,
                        prediction.permutation_index,
                    )?;
                    tb_responses += 1;
                    if joint_hit {
                        tb_joint_hits += 1;
                    }
                    correct_all &= joint_hit;
                    endpoint_pairs.push((best.as_str(), worst.as_str()));
                }
            }
        }

        match task.mode {
            SetwiseEvaluationMode::Top1 => {
                top1_tasks += 1;
                if correct_all {
                    top1_pass_tasks += 1;
                }
                if chosen_ids[0] == chosen_ids[1] && chosen_ids[1] == chosen_ids[2] {
                    top1_consistent_tasks += 1;
                }
            }
            SetwiseEvaluationMode::Bottom1 => {
                bottom1_tasks += 1;
                if correct_all {
                    bottom1_pass_tasks += 1;
                }
                if chosen_ids[0] == chosen_ids[1] && chosen_ids[1] == chosen_ids[2] {
                    bottom1_consistent_tasks += 1;
                }
            }
            SetwiseEvaluationMode::TopAndBottom1 => {
                tb_tasks += 1;
                if correct_all {
                    tb_pass_tasks += 1;
                }
                if endpoint_pairs[0] == endpoint_pairs[1] && endpoint_pairs[1] == endpoint_pairs[2]
                {
                    tb_consistent_tasks += 1;
                }
            }
        }
    }

    Ok(SetwiseAestheticMetrics {
        tasks: tasks.len(),
        responses: predictions.len(),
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
            Some(top1_consistent_tasks as f64 / top1_tasks as f64)
        } else {
            None
        },
        bottom1_tasks,
        bottom1_responses,
        bottom1_ap_at_1: if bottom1_responses > 0 {
            Some(bottom1_hits as f64 / bottom1_responses as f64)
        } else {
            None
        },
        bottom1_pass_3: if bottom1_tasks > 0 {
            Some(bottom1_pass_tasks as f64 / bottom1_tasks as f64)
        } else {
            None
        },
        bottom1_order_consistency: if bottom1_tasks > 0 {
            Some(bottom1_consistent_tasks as f64 / bottom1_tasks as f64)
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
            Some(tb_consistent_tasks as f64 / tb_tasks as f64)
        } else {
            None
        },
        top1_best_position_bias: if top1_responses > 0 {
            Some(top1_position_bias_sum / top1_responses as f64)
        } else {
            None
        },
        bottom1_worst_position_bias: if bottom1_responses > 0 {
            Some(bottom1_position_bias_sum / bottom1_responses as f64)
        } else {
            None
        },
        top_and_bottom_best_position_bias: if tb_responses > 0 {
            Some(tb_best_position_bias_sum / tb_responses as f64)
        } else {
            None
        },
        top_and_bottom_worst_position_bias: if tb_responses > 0 {
            Some(tb_worst_position_bias_sum / tb_responses as f64)
        } else {
            None
        },
    })
}

/// Return selected item's normalized display position centered at zero.
///
/// Position is normalized to [0, 1] across the displayed candidate list and
/// shifted by 0.5. A position-independent selector has expected bias 0;
/// negative means earlier positions are favoured and positive means later
/// positions are favoured. The presentation validator guarantees membership,
/// but this helper still returns a typed error instead of panicking.
fn normalized_display_position_bias(
    candidate_id: &str,
    shown_candidate_ids: &[String],
    task_id: &str,
    permutation_index: u8,
) -> Result<f64, SetwiseAestheticError> {
    let position = shown_candidate_ids
        .iter()
        .position(|shown_id| shown_id == candidate_id)
        .ok_or_else(|| SetwiseAestheticError::CandidateMissingFromPresentation {
            task_id: task_id.to_owned(),
            permutation_index,
            candidate_id: candidate_id.to_owned(),
        })?;
    let last_index = shown_candidate_ids.len().saturating_sub(1);
    if last_index == 0 {
        return Err(SetwiseAestheticError::WrongCandidateCount {
            task_id: task_id.to_owned(),
            permutation_index,
            expected: 2,
            actual: shown_candidate_ids.len(),
        });
    }
    Ok(position as f64 / last_index as f64 - 0.5)
}

fn validate_consensus_ids(
    task: &SetwiseAestheticTask,
    candidates: &HashSet<&str>,
    require_best: bool,
    require_worst: bool,
) -> Result<(), SetwiseAestheticError> {
    if require_best && task.accepted_best_ids.is_empty() {
        return Err(SetwiseAestheticError::EmptyConsensus {
            task_id: task.task_id.clone(),
            endpoint: "best",
        });
    }
    if !require_best && !task.accepted_best_ids.is_empty() {
        return Err(SetwiseAestheticError::UnexpectedConsensus {
            task_id: task.task_id.clone(),
            endpoint: "best",
        });
    }
    if require_worst && task.accepted_worst_ids.is_empty() {
        return Err(SetwiseAestheticError::EmptyConsensus {
            task_id: task.task_id.clone(),
            endpoint: "worst",
        });
    }
    if !require_worst && !task.accepted_worst_ids.is_empty() {
        return Err(SetwiseAestheticError::UnexpectedConsensus {
            task_id: task.task_id.clone(),
            endpoint: "worst",
        });
    }
    let mut seen_best = HashSet::new();
    for candidate_id in &task.accepted_best_ids {
        if !candidates.contains(candidate_id.as_str()) {
            return Err(SetwiseAestheticError::ConsensusCandidateMissing {
                task_id: task.task_id.clone(),
                candidate_id: candidate_id.clone(),
                endpoint: "best",
            });
        }
        if !seen_best.insert(candidate_id.as_str()) {
            return Err(SetwiseAestheticError::DuplicateConsensusCandidate {
                task_id: task.task_id.clone(),
                candidate_id: candidate_id.clone(),
                endpoint: "best",
            });
        }
    }
    let mut seen_worst = HashSet::new();
    for candidate_id in &task.accepted_worst_ids {
        if !candidates.contains(candidate_id.as_str()) {
            return Err(SetwiseAestheticError::ConsensusCandidateMissing {
                task_id: task.task_id.clone(),
                candidate_id: candidate_id.clone(),
                endpoint: "worst",
            });
        }
        if !seen_worst.insert(candidate_id.as_str()) {
            return Err(SetwiseAestheticError::DuplicateConsensusCandidate {
                task_id: task.task_id.clone(),
                candidate_id: candidate_id.clone(),
                endpoint: "worst",
            });
        }
    }
    if require_best && require_worst {
        let worst_set: HashSet<&str> = task.accepted_worst_ids.iter().map(String::as_str).collect();
        if let Some(candidate_id) = task
            .accepted_best_ids
            .iter()
            .find(|id| worst_set.contains(id.as_str()))
        {
            return Err(SetwiseAestheticError::OverlappingConsensusEndpoints {
                task_id: task.task_id.clone(),
                candidate_id: candidate_id.clone(),
            });
        }
    }
    Ok(())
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
        let (accepted_best_ids, accepted_worst_ids) = match mode {
            SetwiseEvaluationMode::Top1 => (vec!["b".to_owned()], vec![]),
            SetwiseEvaluationMode::Bottom1 => (vec![], vec!["d".to_owned()]),
            SetwiseEvaluationMode::TopAndBottom1 => (vec!["b".to_owned()], vec!["d".to_owned()]),
        };
        SetwiseAestheticTask {
            task_id: "landscape-01".to_owned(),
            mode,
            candidate_ids: vec![
                "a".to_owned(),
                "b".to_owned(),
                "c".to_owned(),
                "d".to_owned(),
            ],
            accepted_best_ids,
            accepted_worst_ids,
        }
    }

    fn prediction(
        index: u8,
        shown: &[&str],
        best: Option<&str>,
        worst: Option<&str>,
    ) -> SetwiseAestheticPrediction {
        SetwiseAestheticPrediction {
            task_id: "landscape-01".to_owned(),
            permutation_index: index,
            shown_candidate_ids: shown.iter().map(|id| (*id).to_owned()).collect(),
            predicted_best_id: best.map(str::to_owned),
            predicted_worst_id: worst.map(str::to_owned),
        }
    }

    fn csv_columns() -> SetwiseCsvColumns {
        SetwiseCsvColumns {
            task_id: "task_id".to_owned(),
            mode: "mode".to_owned(),
            candidate_id: "candidate_id".to_owned(),
            candidate_order: "candidate_order".to_owned(),
            accepted_best: "accepted_best".to_owned(),
            accepted_worst: "accepted_worst".to_owned(),
        }
    }

    #[test]
    fn normalized_csv_loader_preserves_candidate_order_and_vab_modes() {
        let csv = b"task_id,mode,candidate_id,candidate_order,accepted_best,accepted_worst\n\
top-task,pick_best,img-b,1,true,false\n\
top-task,pick_best,img-a,0,false,false\n\
bottom-task,pick_worst,img-d,1,false,true\n\
bottom-task,pick_worst,img-c,0,false,false\n\
both-task,pick_best_and_worst,img-f,1,false,false\n\
both-task,pick_best_and_worst,img-e,0,true,false\n\
both-task,pick_best_and_worst,img-g,2,false,true\n";
        let tasks = load_setwise_aesthetic_tasks_csv(csv.as_slice(), &csv_columns(), 2, 6).unwrap();
        assert_eq!(tasks.len(), 3);
        assert_eq!(tasks[0].candidate_ids, vec!["img-a", "img-b"]);
        assert_eq!(tasks[0].accepted_best_ids, vec!["img-b"]);
        assert_eq!(tasks[0].mode, SetwiseEvaluationMode::Top1);
        assert_eq!(tasks[1].mode, SetwiseEvaluationMode::Bottom1);
        assert_eq!(tasks[1].accepted_worst_ids, vec!["img-d"]);
        assert_eq!(tasks[2].mode, SetwiseEvaluationMode::TopAndBottom1);
        assert_eq!(tasks[2].accepted_best_ids, vec!["img-e"]);
        assert_eq!(tasks[2].accepted_worst_ids, vec!["img-g"]);
    }

    #[test]
    fn normalized_csv_loader_enforces_vab_candidate_count_bounds() {
        let csv = b"task_id,mode,candidate_id,candidate_order,accepted_best,accepted_worst\n\
t,pick_best,a,0,true,false\n\
t,pick_best,b,1,false,false\n\
t,pick_best,c,2,false,false\n\
t,pick_best,d,3,false,false\n\
t,pick_best,e,4,false,false\n\
t,pick_best,f,5,false,false\n\
t,pick_best,g,6,false,false\n";
        let error =
            load_setwise_aesthetic_tasks_csv(csv.as_slice(), &csv_columns(), 2, 6).unwrap_err();
        assert!(matches!(
            error,
            SetwiseAestheticError::CandidateCountOutOfRange {
                candidate_count: 7,
                ..
            }
        ));
    }

    #[test]
    fn rejects_duplicate_consensus_ids() {
        let mut invalid = task(SetwiseEvaluationMode::Top1);
        invalid.accepted_best_ids = vec!["b".to_owned(), "b".to_owned()];
        let predictions = vec![
            prediction(0, &["a", "b", "c", "d"], Some("b"), None),
            prediction(1, &["d", "c", "b", "a"], Some("b"), None),
            prediction(2, &["c", "a", "d", "b"], Some("b"), None),
        ];
        let error = score_setwise_aesthetics(&[invalid], &predictions).unwrap_err();
        assert!(matches!(
            error,
            SetwiseAestheticError::DuplicateConsensusCandidate {
                endpoint: "best",
                ..
            }
        ));
    }

    #[test]
    fn normalized_csv_loader_rejects_inconsistent_mode() {
        let csv = b"task_id,mode,candidate_id,candidate_order,accepted_best,accepted_worst\n\
t,pick_best,a,0,true,false\n\
t,pick_worst,b,1,false,true\n";
        let error =
            load_setwise_aesthetic_tasks_csv(csv.as_slice(), &csv_columns(), 2, 6).unwrap_err();
        assert!(matches!(
            error,
            SetwiseAestheticError::InconsistentTaskMode { .. }
        ));
    }

    #[test]
    fn normalized_csv_loader_rejects_non_contiguous_candidate_order() {
        let csv = b"task_id,mode,candidate_id,candidate_order,accepted_best,accepted_worst\n\
t,pick_best,a,1,true,false\n\
t,pick_best,b,2,false,false\n";
        let error =
            load_setwise_aesthetic_tasks_csv(csv.as_slice(), &csv_columns(), 2, 6).unwrap_err();
        assert!(matches!(
            error,
            SetwiseAestheticError::NonContiguousCandidateOrder { .. }
        ));
    }

    #[test]
    fn top1_protocol_scores_best_choice_over_three_presentations() {
        let predictions = vec![
            prediction(0, &["a", "b", "c", "d"], Some("b"), None),
            prediction(1, &["d", "c", "b", "a"], Some("b"), None),
            prediction(2, &["c", "a", "d", "b"], Some("b"), None),
        ];
        let metrics =
            score_setwise_aesthetics(&[task(SetwiseEvaluationMode::Top1)], &predictions).unwrap();
        assert_eq!(metrics.top1_ap_at_1, Some(1.0));
        assert_eq!(metrics.top1_pass_3, Some(1.0));
        assert_eq!(metrics.bottom1_tasks, 0);
        assert_eq!(metrics.top_and_bottom_tasks, 0);
    }

    #[test]
    fn bottom1_protocol_scores_worst_choice_over_three_presentations() {
        let predictions = vec![
            prediction(0, &["a", "b", "c", "d"], None, Some("d")),
            prediction(1, &["d", "c", "b", "a"], None, Some("d")),
            prediction(2, &["c", "a", "d", "b"], None, Some("d")),
        ];
        let metrics =
            score_setwise_aesthetics(&[task(SetwiseEvaluationMode::Bottom1)], &predictions)
                .unwrap();
        assert_eq!(metrics.bottom1_ap_at_1, Some(1.0));
        assert_eq!(metrics.bottom1_pass_3, Some(1.0));
        assert_eq!(metrics.top1_tasks, 0);
    }

    #[test]
    fn top_and_bottom_protocol_scores_both_endpoints() {
        let predictions = vec![
            prediction(0, &["a", "b", "c", "d"], Some("b"), Some("d")),
            prediction(1, &["d", "c", "b", "a"], Some("b"), Some("d")),
            prediction(2, &["c", "a", "d", "b"], Some("b"), Some("d")),
        ];
        let metrics =
            score_setwise_aesthetics(&[task(SetwiseEvaluationMode::TopAndBottom1)], &predictions)
                .unwrap();
        assert_eq!(metrics.top_and_bottom_ap_at_1, Some(1.0));
        assert_eq!(metrics.top_and_bottom_pass_3, Some(1.0));
    }

    #[test]
    fn normalized_position_bias_exposes_first_and_last_choice_shortcuts() {
        let mut top_task = task(SetwiseEvaluationMode::Top1);
        top_task.task_id = "top".to_owned();
        let mut bottom_task = task(SetwiseEvaluationMode::Bottom1);
        bottom_task.task_id = "bottom".to_owned();
        let mut combined_task = task(SetwiseEvaluationMode::TopAndBottom1);
        combined_task.task_id = "combined".to_owned();

        let orders = [
            ["a", "b", "c", "d"],
            ["d", "c", "b", "a"],
            ["c", "a", "d", "b"],
        ];
        let mut predictions = Vec::new();
        for (index, order) in orders.iter().enumerate() {
            let mut top = prediction(index as u8, order, Some(order[0]), None);
            top.task_id = "top".to_owned();
            predictions.push(top);

            let mut bottom = prediction(index as u8, order, None, Some(order[3]));
            bottom.task_id = "bottom".to_owned();
            predictions.push(bottom);

            let mut combined =
                prediction(index as u8, order, Some(order[0]), Some(order[3]));
            combined.task_id = "combined".to_owned();
            predictions.push(combined);
        }

        let metrics = score_setwise_aesthetics(
            &[top_task, bottom_task, combined_task],
            &predictions,
        )
        .unwrap();
        assert_eq!(metrics.top1_best_position_bias, Some(-0.5));
        assert_eq!(metrics.bottom1_worst_position_bias, Some(0.5));
        assert_eq!(metrics.top_and_bottom_best_position_bias, Some(-0.5));
        assert_eq!(metrics.top_and_bottom_worst_position_bias, Some(0.5));
    }

    #[test]
    fn position_bias_only_reports_metrics_for_present_task_modes() {
        let predictions = vec![
            prediction(0, &["a", "b", "c", "d"], Some("b"), None),
            prediction(1, &["d", "c", "b", "a"], Some("b"), None),
            prediction(2, &["c", "a", "d", "b"], Some("b"), None),
        ];
        let metrics =
            score_setwise_aesthetics(&[task(SetwiseEvaluationMode::Top1)], &predictions)
                .unwrap();
        assert_eq!(metrics.top1_best_position_bias, Some(1.0 / 6.0));
        assert_eq!(metrics.bottom1_worst_position_bias, None);
        assert_eq!(metrics.top_and_bottom_best_position_bias, None);
        assert_eq!(metrics.top_and_bottom_worst_position_bias, None);
    }

    #[test]
    fn accepts_repeated_order_as_randomization_outcome() {
        let predictions = vec![
            prediction(0, &["a", "b", "c", "d"], Some("b"), None),
            prediction(1, &["a", "b", "c", "d"], Some("b"), None),
            prediction(2, &["c", "a", "d", "b"], Some("b"), None),
        ];
        let metrics =
            score_setwise_aesthetics(&[task(SetwiseEvaluationMode::Top1)], &predictions).unwrap();
        assert_eq!(metrics.top1_ap_at_1, Some(1.0));
    }

    #[test]
    fn preserves_consensus_ties() {
        let mut tied = task(SetwiseEvaluationMode::TopAndBottom1);
        tied.accepted_best_ids = vec!["a".to_owned(), "b".to_owned()];
        tied.accepted_worst_ids = vec!["c".to_owned(), "d".to_owned()];
        let predictions = vec![
            prediction(0, &["a", "b", "c", "d"], Some("a"), Some("d")),
            prediction(1, &["d", "c", "b", "a"], Some("b"), Some("c")),
            prediction(2, &["c", "a", "d", "b"], Some("a"), Some("d")),
        ];
        let metrics = score_setwise_aesthetics(&[tied], &predictions).unwrap();
        assert_eq!(metrics.top_and_bottom_pass_3, Some(1.0));
    }

    #[test]
    fn rejects_incomplete_permutation_coverage() {
        let error = score_setwise_aesthetics(
            &[task(SetwiseEvaluationMode::Top1)],
            &[
                prediction(0, &["a", "b", "c", "d"], Some("b"), None),
                prediction(1, &["d", "c", "b", "a"], Some("b"), None),
            ],
        )
        .unwrap_err();
        assert!(matches!(
            error,
            SetwiseAestheticError::MissingPermutation { .. }
        ));
    }

    #[test]
    fn rejects_duplicate_candidates_in_a_presentation() {
        let error = score_setwise_aesthetics(
            &[task(SetwiseEvaluationMode::Top1)],
            &[
                prediction(0, &["a", "a", "c", "d"], Some("b"), None),
                prediction(1, &["d", "c", "b", "a"], Some("b"), None),
                prediction(2, &["c", "a", "d", "b"], Some("b"), None),
            ],
        )
        .unwrap_err();
        assert!(matches!(
            error,
            SetwiseAestheticError::DuplicatePresentedCandidate { .. }
        ));
    }

    #[test]
    fn mixed_task_modes_keep_separate_denominators() {
        let mut top = task(SetwiseEvaluationMode::Top1);
        top.task_id = "top".to_owned();
        let mut bottom = task(SetwiseEvaluationMode::Bottom1);
        bottom.task_id = "bottom".to_owned();
        let mut both = task(SetwiseEvaluationMode::TopAndBottom1);
        both.task_id = "both".to_owned();

        let mut predictions = Vec::new();
        for (task_id, mode) in [
            ("top", SetwiseEvaluationMode::Top1),
            ("bottom", SetwiseEvaluationMode::Bottom1),
            ("both", SetwiseEvaluationMode::TopAndBottom1),
        ] {
            for index in 0..3 {
                let order = match index {
                    0 => ["a", "b", "c", "d"],
                    1 => ["d", "c", "b", "a"],
                    _ => ["c", "a", "d", "b"],
                };
                let mut row = prediction(
                    index,
                    &order,
                    match mode {
                        SetwiseEvaluationMode::Top1 | SetwiseEvaluationMode::TopAndBottom1 => {
                            Some("b")
                        }
                        SetwiseEvaluationMode::Bottom1 => None,
                    },
                    match mode {
                        SetwiseEvaluationMode::Bottom1 | SetwiseEvaluationMode::TopAndBottom1 => {
                            Some("d")
                        }
                        SetwiseEvaluationMode::Top1 => None,
                    },
                );
                row.task_id = task_id.to_owned();
                predictions.push(row);
            }
        }

        let metrics = score_setwise_aesthetics(&[top, bottom, both], &predictions).unwrap();
        assert_eq!(metrics.tasks, 3);
        assert_eq!(metrics.responses, 9);
        assert_eq!(metrics.top1_tasks, 1);
        assert_eq!(metrics.top1_responses, 3);
        assert_eq!(metrics.top1_ap_at_1, Some(1.0));
        assert_eq!(metrics.top1_pass_3, Some(1.0));
        assert_eq!(metrics.bottom1_tasks, 1);
        assert_eq!(metrics.bottom1_responses, 3);
        assert_eq!(metrics.bottom1_ap_at_1, Some(1.0));
        assert_eq!(metrics.bottom1_pass_3, Some(1.0));
        assert_eq!(metrics.top_and_bottom_tasks, 1);
        assert_eq!(metrics.top_and_bottom_responses, 3);
        assert_eq!(metrics.top_and_bottom_ap_at_1, Some(1.0));
        assert_eq!(metrics.top_and_bottom_pass_3, Some(1.0));
    }

    #[test]
    fn rejects_endpoint_predictions_not_requested_by_task_mode() {
        let predictions = vec![
            prediction(0, &["a", "b", "c", "d"], Some("b"), Some("d")),
            prediction(1, &["d", "c", "b", "a"], Some("b"), Some("d")),
            prediction(2, &["c", "a", "d", "b"], Some("b"), Some("d")),
        ];
        let error = score_setwise_aesthetics(&[task(SetwiseEvaluationMode::Top1)], &predictions)
            .unwrap_err();
        assert!(matches!(
            error,
            SetwiseAestheticError::UnexpectedPredictedWorst { .. }
        ));
    }

    #[test]
    fn rejects_best_worst_overlap_in_consensus() {
        let mut invalid = task(SetwiseEvaluationMode::TopAndBottom1);
        invalid.accepted_worst_ids = vec!["b".to_owned()];
        let predictions = vec![
            prediction(0, &["a", "b", "c", "d"], Some("b"), Some("d")),
            prediction(1, &["d", "c", "b", "a"], Some("b"), Some("d")),
            prediction(2, &["c", "a", "d", "b"], Some("b"), Some("d")),
        ];
        let error = score_setwise_aesthetics(&[invalid], &predictions).unwrap_err();
        assert!(matches!(
            error,
            SetwiseAestheticError::OverlappingConsensusEndpoints { .. }
        ));
    }
}
