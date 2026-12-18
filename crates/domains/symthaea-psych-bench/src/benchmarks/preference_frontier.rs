// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! Context-defined multi-objective preference and Pareto-frontier evaluation.
//!
//! This module refuses to force incomparable candidates into a single score.
//! An evaluation context supplies its objective definitions, directions,
//! normalized hard-constraint thresholds, and comparison tolerance. The
//! output is a Pareto relation and a feasible non-dominated set, not a universal
//! quality or taste scalar.
//!
//! Human preference is a separate observation. Pareto equivalence means only
//! that the candidates are equivalent on the declared objectives within the
//! declared tolerance; it does not assert that a person must be indifferent.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Objective direction is part of the evaluation contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectiveDirection {
    HigherIsBetter,
    LowerIsBetter,
}

/// A named objective for one evaluation context.
///
/// minimum_acceptable_utility, when present, is a hard constraint on the
/// direction-normalized utility in [0, 1]. A candidate below it is infeasible
/// and cannot compensate by scoring highly on another objective.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObjectiveDefinition {
    pub id: String,
    pub lower_bound: f64,
    pub upper_bound: f64,
    pub direction: ObjectiveDirection,
    pub minimum_acceptable_utility: Option<f64>,
}

/// A single normalized or raw objective observation. Raw values are supplied;
/// the scorer normalizes using the exact ObjectiveDefinition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObjectiveValue {
    pub objective_id: String,
    pub value: f64,
}

/// Full objective vector for a candidate in one context.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateProfile {
    pub candidate_id: String,
    pub values: Vec<ObjectiveValue>,
}

/// Pareto relation after applying feasibility constraints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParetoRelation {
    LeftDominates,
    RightDominates,
    EquivalentOnDeclaredObjectives,
    Incomparable,
    LeftOnlyFeasible,
    RightOnlyFeasible,
    NeitherFeasible,
}

/// Auditable result of one contextual candidate comparison.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParetoComparison {
    pub left_id: String,
    pub right_id: String,
    pub relation: ParetoRelation,
    pub left_hard_constraint_violations: Vec<String>,
    pub right_hard_constraint_violations: Vec<String>,
    pub left_better_on: Vec<String>,
    pub right_better_on: Vec<String>,
    pub equivalent_on: Vec<String>,
}

/// Feasible and non-dominated candidates for one fixed context.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParetoFrontier {
    pub feasible_candidate_ids: Vec<String>,
    pub infeasible_candidate_ids: Vec<String>,
    pub frontier_candidate_ids: Vec<String>,
}

/// Input and schema errors fail closed; no missing objective is silently
/// removed from the comparison.
#[derive(Debug, Clone, PartialEq)]
pub enum ParetoError {
    EmptyObjectives,
    EmptyCandidates,
    EmptyObjectiveId {
        index: usize,
    },
    DuplicateObjectiveId {
        objective_id: String,
    },
    InvalidBounds {
        objective_id: String,
    },
    InvalidHardThreshold {
        objective_id: String,
        value: f64,
    },
    EmptyCandidateId {
        index: usize,
    },
    DuplicateCandidateId {
        candidate_id: String,
    },
    DuplicateObjectiveValue {
        candidate_id: String,
        objective_id: String,
    },
    MissingObjectiveValue {
        candidate_id: String,
        objective_id: String,
    },
    UnexpectedObjectiveValue {
        candidate_id: String,
        objective_id: String,
    },
    NonFiniteObjectiveValue {
        candidate_id: String,
        objective_id: String,
        value: f64,
    },
    ObjectiveOutOfBounds {
        candidate_id: String,
        objective_id: String,
        value: f64,
        lower: f64,
        upper: f64,
    },
    InvalidTolerance(f64),
    SameCandidate(String),
}

impl fmt::Display for ParetoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyObjectives => write!(f, "at least one objective is required"),
            Self::EmptyCandidates => write!(f, "at least one candidate is required"),
            Self::EmptyObjectiveId { index } => write!(f, "objective ID at index {index} is empty"),
            Self::DuplicateObjectiveId { objective_id } => {
                write!(f, "duplicate objective ID {objective_id}")
            }
            Self::InvalidBounds { objective_id } => {
                write!(f, "objective {objective_id} has invalid bounds")
            }
            Self::InvalidHardThreshold {
                objective_id,
                value,
            } => write!(
                f,
                "objective {objective_id} hard threshold {value} is outside [0, 1]"
            ),
            Self::EmptyCandidateId { index } => write!(f, "candidate ID at index {index} is empty"),
            Self::DuplicateCandidateId { candidate_id } => {
                write!(f, "duplicate candidate ID {candidate_id}")
            }
            Self::DuplicateObjectiveValue {
                candidate_id,
                objective_id,
            } => {
                write!(
                    f,
                    "candidate {candidate_id} repeats objective {objective_id}"
                )
            }
            Self::MissingObjectiveValue {
                candidate_id,
                objective_id,
            } => {
                write!(
                    f,
                    "candidate {candidate_id} is missing objective {objective_id}"
                )
            }
            Self::UnexpectedObjectiveValue {
                candidate_id,
                objective_id,
            } => {
                write!(
                    f,
                    "candidate {candidate_id} has undeclared objective {objective_id}"
                )
            }
            Self::NonFiniteObjectiveValue {
                candidate_id,
                objective_id,
                value,
            } => write!(
                f,
                "candidate {candidate_id} objective {objective_id} is not finite: {value}"
            ),
            Self::ObjectiveOutOfBounds {
                candidate_id,
                objective_id,
                value,
                lower,
                upper,
            } => write!(
                f,
                "candidate {candidate_id} objective {objective_id} value {value} is outside [{lower}, {upper}]"
            ),
            Self::InvalidTolerance(value) => {
                write!(
                    f,
                    "comparison tolerance must be finite and in [0, 1], got {value}"
                )
            }
            Self::SameCandidate(candidate_id) => {
                write!(f, "cannot compare candidate {candidate_id} with itself")
            }
        }
    }
}

impl std::error::Error for ParetoError {}

/// Compare two candidates without scalarizing their declared objective vector.
pub fn compare_candidates(
    objectives: &[ObjectiveDefinition],
    left: &CandidateProfile,
    right: &CandidateProfile,
    tolerance: f64,
) -> Result<ParetoComparison, ParetoError> {
    let definitions = validate_objectives(objectives)?;
    validate_tolerance(tolerance)?;
    if left.candidate_id.trim().is_empty() {
        return Err(ParetoError::EmptyCandidateId { index: 0 });
    }
    if right.candidate_id.trim().is_empty() {
        return Err(ParetoError::EmptyCandidateId { index: 1 });
    }
    if left.candidate_id == right.candidate_id {
        return Err(ParetoError::SameCandidate(left.candidate_id.clone()));
    }

    let left_values = normalize_profile(objectives, &definitions, left)?;
    let right_values = normalize_profile(objectives, &definitions, right)?;
    let left_violations = hard_constraint_violations(objectives, &left_values);
    let right_violations = hard_constraint_violations(objectives, &right_values);

    let relation = match (left_violations.is_empty(), right_violations.is_empty()) {
        (true, false) => ParetoRelation::LeftOnlyFeasible,
        (false, true) => ParetoRelation::RightOnlyFeasible,
        (false, false) => ParetoRelation::NeitherFeasible,
        (true, true) => {
            let mut left_better = false;
            let mut right_better = false;
            let mut left_better_on = Vec::new();
            let mut right_better_on = Vec::new();
            let mut equivalent_on = Vec::new();

            for objective in objectives {
                let left_value = left_values[&objective.id];
                let right_value = right_values[&objective.id];
                if left_value > right_value + tolerance {
                    left_better = true;
                    left_better_on.push(objective.id.clone());
                } else if right_value > left_value + tolerance {
                    right_better = true;
                    right_better_on.push(objective.id.clone());
                } else {
                    equivalent_on.push(objective.id.clone());
                }
            }

            let relation = match (left_better, right_better) {
                (true, false) => ParetoRelation::LeftDominates,
                (false, true) => ParetoRelation::RightDominates,
                (false, false) => ParetoRelation::EquivalentOnDeclaredObjectives,
                (true, true) => ParetoRelation::Incomparable,
            };
            return Ok(ParetoComparison {
                left_id: left.candidate_id.clone(),
                right_id: right.candidate_id.clone(),
                relation,
                left_hard_constraint_violations: left_violations,
                right_hard_constraint_violations: right_violations,
                left_better_on,
                right_better_on,
                equivalent_on,
            });
        }
    };

    Ok(ParetoComparison {
        left_id: left.candidate_id.clone(),
        right_id: right.candidate_id.clone(),
        relation,
        left_hard_constraint_violations: left_violations,
        right_hard_constraint_violations: right_violations,
        left_better_on: Vec::new(),
        right_better_on: Vec::new(),
        equivalent_on: Vec::new(),
    })
}

/// Compute the feasible non-dominated set for one context.
pub fn pareto_frontier(
    objectives: &[ObjectiveDefinition],
    candidates: &[CandidateProfile],
    tolerance: f64,
) -> Result<ParetoFrontier, ParetoError> {
    if candidates.is_empty() {
        return Err(ParetoError::EmptyCandidates);
    }
    validate_tolerance(tolerance)?;
    let definitions = validate_objectives(objectives)?;

    let mut ids = BTreeSet::new();
    let mut normalized = BTreeMap::new();
    for (index, candidate) in candidates.iter().enumerate() {
        if candidate.candidate_id.trim().is_empty() {
            return Err(ParetoError::EmptyCandidateId { index });
        }
        if !ids.insert(candidate.candidate_id.clone()) {
            return Err(ParetoError::DuplicateCandidateId {
                candidate_id: candidate.candidate_id.clone(),
            });
        }
        normalized.insert(
            candidate.candidate_id.clone(),
            normalize_profile(objectives, &definitions, candidate)?,
        );
    }

    let mut feasible = Vec::new();
    let mut infeasible = Vec::new();
    for candidate in candidates {
        if hard_constraint_violations(objectives, &normalized[&candidate.candidate_id]).is_empty() {
            feasible.push(candidate.candidate_id.clone());
        } else {
            infeasible.push(candidate.candidate_id.clone());
        }
    }

    let mut frontier = Vec::new();
    for candidate in candidates {
        if !feasible.contains(&candidate.candidate_id) {
            continue;
        }
        let mut dominated = false;
        for other in candidates {
            if other.candidate_id == candidate.candidate_id
                || !feasible.contains(&other.candidate_id)
            {
                continue;
            }
            let comparison = compare_candidates(objectives, other, candidate, tolerance)?;
            if comparison.relation == ParetoRelation::LeftDominates {
                dominated = true;
                break;
            }
        }
        if !dominated {
            frontier.push(candidate.candidate_id.clone());
        }
    }

    feasible.sort();
    infeasible.sort();
    frontier.sort();
    Ok(ParetoFrontier {
        feasible_candidate_ids: feasible,
        infeasible_candidate_ids: infeasible,
        frontier_candidate_ids: frontier,
    })
}

fn validate_tolerance(tolerance: f64) -> Result<(), ParetoError> {
    if !tolerance.is_finite() || !(0.0..=1.0).contains(&tolerance) {
        return Err(ParetoError::InvalidTolerance(tolerance));
    }
    Ok(())
}

fn validate_objectives(
    objectives: &[ObjectiveDefinition],
) -> Result<BTreeMap<String, ObjectiveDefinition>, ParetoError> {
    if objectives.is_empty() {
        return Err(ParetoError::EmptyObjectives);
    }
    let mut definitions = BTreeMap::new();
    for (index, objective) in objectives.iter().enumerate() {
        if objective.id.trim().is_empty() {
            return Err(ParetoError::EmptyObjectiveId { index });
        }
        if !objective.lower_bound.is_finite()
            || !objective.upper_bound.is_finite()
            || objective.lower_bound >= objective.upper_bound
        {
            return Err(ParetoError::InvalidBounds {
                objective_id: objective.id.clone(),
            });
        }
        if let Some(threshold) = objective.minimum_acceptable_utility {
            if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
                return Err(ParetoError::InvalidHardThreshold {
                    objective_id: objective.id.clone(),
                    value: threshold,
                });
            }
        }
        if definitions
            .insert(objective.id.clone(), objective.clone())
            .is_some()
        {
            return Err(ParetoError::DuplicateObjectiveId {
                objective_id: objective.id.clone(),
            });
        }
    }
    Ok(definitions)
}

fn normalize_profile(
    objectives: &[ObjectiveDefinition],
    definitions: &BTreeMap<String, ObjectiveDefinition>,
    candidate: &CandidateProfile,
) -> Result<BTreeMap<String, f64>, ParetoError> {
    let mut raw_values = BTreeMap::new();
    for value in &candidate.values {
        if !definitions.contains_key(&value.objective_id) {
            return Err(ParetoError::UnexpectedObjectiveValue {
                candidate_id: candidate.candidate_id.clone(),
                objective_id: value.objective_id.clone(),
            });
        }
        if !value.value.is_finite() {
            return Err(ParetoError::NonFiniteObjectiveValue {
                candidate_id: candidate.candidate_id.clone(),
                objective_id: value.objective_id.clone(),
                value: value.value,
            });
        }
        let definition = &definitions[&value.objective_id];
        if value.value < definition.lower_bound || value.value > definition.upper_bound {
            return Err(ParetoError::ObjectiveOutOfBounds {
                candidate_id: candidate.candidate_id.clone(),
                objective_id: value.objective_id.clone(),
                value: value.value,
                lower: definition.lower_bound,
                upper: definition.upper_bound,
            });
        }
        if raw_values
            .insert(value.objective_id.clone(), value.value)
            .is_some()
        {
            return Err(ParetoError::DuplicateObjectiveValue {
                candidate_id: candidate.candidate_id.clone(),
                objective_id: value.objective_id.clone(),
            });
        }
    }

    let mut normalized = BTreeMap::new();
    for objective in objectives {
        let value =
            *raw_values
                .get(&objective.id)
                .ok_or_else(|| ParetoError::MissingObjectiveValue {
                    candidate_id: candidate.candidate_id.clone(),
                    objective_id: objective.id.clone(),
                })?;
        let span = objective.upper_bound - objective.lower_bound;
        let utility = match objective.direction {
            ObjectiveDirection::HigherIsBetter => (value - objective.lower_bound) / span,
            ObjectiveDirection::LowerIsBetter => (objective.upper_bound - value) / span,
        };
        normalized.insert(objective.id.clone(), utility);
    }
    Ok(normalized)
}

fn hard_constraint_violations(
    objectives: &[ObjectiveDefinition],
    normalized: &BTreeMap<String, f64>,
) -> Vec<String> {
    objectives
        .iter()
        .filter_map(|objective| {
            objective
                .minimum_acceptable_utility
                .filter(|threshold| normalized[&objective.id] < *threshold)
                .map(|_| objective.id.clone())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn objective(
        id: &str,
        direction: ObjectiveDirection,
        hard_threshold: Option<f64>,
    ) -> ObjectiveDefinition {
        ObjectiveDefinition {
            id: id.to_owned(),
            lower_bound: 0.0,
            upper_bound: 1.0,
            direction,
            minimum_acceptable_utility: hard_threshold,
        }
    }

    fn candidate(id: &str, values: &[(&str, f64)]) -> CandidateProfile {
        CandidateProfile {
            candidate_id: id.to_owned(),
            values: values
                .iter()
                .map(|(objective_id, value)| ObjectiveValue {
                    objective_id: (*objective_id).to_owned(),
                    value: *value,
                })
                .collect(),
        }
    }

    #[test]
    fn tradeoffs_remain_incomparable_instead_of_being_scalarized() {
        let objectives = vec![
            objective("musicality", ObjectiveDirection::HigherIsBetter, None),
            objective("novelty", ObjectiveDirection::HigherIsBetter, None),
            objective("preservation", ObjectiveDirection::HigherIsBetter, None),
        ];
        let left = candidate(
            "left",
            &[("musicality", 0.9), ("novelty", 0.3), ("preservation", 0.8)],
        );
        let right = candidate(
            "right",
            &[("musicality", 0.6), ("novelty", 0.9), ("preservation", 0.8)],
        );
        let result = compare_candidates(&objectives, &left, &right, 1e-9).unwrap();
        assert_eq!(result.relation, ParetoRelation::Incomparable);
        assert_eq!(result.left_better_on, vec!["musicality".to_owned()]);
        assert_eq!(result.right_better_on, vec!["novelty".to_owned()]);
        assert_eq!(result.equivalent_on, vec!["preservation".to_owned()]);
    }

    #[test]
    fn lower_is_better_dimensions_are_normalized_correctly() {
        let objectives = vec![
            objective("quality", ObjectiveDirection::HigherIsBetter, None),
            objective("cost", ObjectiveDirection::LowerIsBetter, None),
        ];
        let a = candidate("a", &[("quality", 0.8), ("cost", 0.2)]);
        let b = candidate("b", &[("quality", 0.7), ("cost", 0.3)]);
        assert_eq!(
            compare_candidates(&objectives, &a, &b, 1e-9)
                .unwrap()
                .relation,
            ParetoRelation::LeftDominates
        );
    }

    #[test]
    fn hard_constraints_cannot_be_compensated_by_other_dimensions() {
        let objectives = vec![
            objective("agency", ObjectiveDirection::HigherIsBetter, Some(0.8)),
            objective("novelty", ObjectiveDirection::HigherIsBetter, None),
        ];
        let unsafe_candidate = candidate("unsafe", &[("agency", 0.2), ("novelty", 1.0)]);
        let safe_candidate = candidate("safe", &[("agency", 0.9), ("novelty", 0.4)]);
        let result =
            compare_candidates(&objectives, &unsafe_candidate, &safe_candidate, 1e-9).unwrap();
        assert_eq!(result.relation, ParetoRelation::RightOnlyFeasible);
        assert_eq!(
            result.left_hard_constraint_violations,
            vec!["agency".to_owned()]
        );
    }

    #[test]
    fn frontier_excludes_infeasible_and_dominated_candidates() {
        let objectives = vec![
            objective("coherence", ObjectiveDirection::HigherIsBetter, Some(0.5)),
            objective("novelty", ObjectiveDirection::HigherIsBetter, None),
        ];
        let candidates = vec![
            candidate("frontier-a", &[("coherence", 0.9), ("novelty", 0.5)]),
            candidate("frontier-b", &[("coherence", 0.5), ("novelty", 0.95)]),
            candidate("dominated", &[("coherence", 0.6), ("novelty", 0.4)]),
            candidate("infeasible", &[("coherence", 0.2), ("novelty", 1.0)]),
        ];
        let result = pareto_frontier(&objectives, &candidates, 1e-9).unwrap();
        assert_eq!(
            result.frontier_candidate_ids,
            vec!["frontier-a".to_owned(), "frontier-b".to_owned()]
        );
        assert_eq!(result.infeasible_candidate_ids, vec!["infeasible"]);
        assert!(
            result
                .feasible_candidate_ids
                .contains(&"dominated".to_owned())
        );
    }

    #[test]
    fn equivalent_vectors_do_not_invent_a_winner() {
        let objectives = vec![
            objective("craft", ObjectiveDirection::HigherIsBetter, None),
            objective("fit", ObjectiveDirection::HigherIsBetter, None),
        ];
        let left = candidate("a", &[("craft", 0.7), ("fit", 0.8)]);
        let right = candidate("b", &[("craft", 0.7), ("fit", 0.8)]);
        assert_eq!(
            compare_candidates(&objectives, &left, &right, 0.0)
                .unwrap()
                .relation,
            ParetoRelation::EquivalentOnDeclaredObjectives
        );
    }

    #[test]
    fn missing_duplicate_or_out_of_range_objectives_fail_closed() {
        let objectives = vec![
            objective("x", ObjectiveDirection::HigherIsBetter, None),
            objective("y", ObjectiveDirection::LowerIsBetter, None),
        ];
        let missing = candidate("missing", &[("x", 0.5)]);
        let other = candidate("other", &[("x", 0.5), ("y", 0.5)]);
        assert!(matches!(
            compare_candidates(&objectives, &missing, &other, 0.0),
            Err(ParetoError::MissingObjectiveValue { .. })
        ));
        let duplicate = CandidateProfile {
            candidate_id: "dup".to_owned(),
            values: vec![
                ObjectiveValue {
                    objective_id: "x".to_owned(),
                    value: 0.2,
                },
                ObjectiveValue {
                    objective_id: "x".to_owned(),
                    value: 0.3,
                },
                ObjectiveValue {
                    objective_id: "y".to_owned(),
                    value: 0.2,
                },
            ],
        };
        assert!(matches!(
            compare_candidates(&objectives, &duplicate, &other, 0.0),
            Err(ParetoError::DuplicateObjectiveValue { .. })
        ));
        let out_of_range = candidate("range", &[("x", 2.0), ("y", 0.5)]);
        assert!(matches!(
            compare_candidates(&objectives, &out_of_range, &other, 0.0),
            Err(ParetoError::ObjectiveOutOfBounds { .. })
        ));
    }

    #[test]
    fn invalid_tolerance_is_rejected_by_frontier_builder() {
        let objectives = vec![objective(
            "quality",
            ObjectiveDirection::HigherIsBetter,
            None,
        )];
        let candidates = vec![candidate("a", &[("quality", 0.5)])];
        assert!(matches!(
            pareto_frontier(&objectives, &candidates, f64::NAN),
            Err(ParetoError::InvalidTolerance(_))
        ));
    }
}
