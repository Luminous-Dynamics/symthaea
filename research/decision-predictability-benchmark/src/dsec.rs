//! Prior-free Decision-Sufficient Experiment Cost (DSEC) frontier.
//!
//! This module is a metric/frontier adapter over the existing finite-horizon
//! sequential oracle and its independent exhaustive policy-tree enumerator.
//! It is evaluator-only: complete policy trees and hidden-state supports must
//! never be disclosed to the candidate.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::{self, Display, Formatter};

use crate::sequential::{
    SequentialOracleError, SequentialPolicyNode, SequentialPolicyValue,
    SequentialRobustProblem, SequentialTerminalResourcePath,
    enumerate_sequential_policy_candidates, evaluate_sequential_robust,
};

const DSEC_TOLERANCE: f64 = 1.0e-12;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DecisionSufficiencyCriterion {
    /// One terminal decision must be optimal in every state on every branch.
    Exact,
    /// Maximum per-state regret at every terminal leaf must not exceed epsilon.
    Epsilon { maximum_regret: f64 },
}

impl DecisionSufficiencyCriterion {
    fn maximum_regret(self) -> f64 {
        match self {
            Self::Exact => DSEC_TOLERANCE,
            Self::Epsilon { maximum_regret } => maximum_regret,
        }
    }

    fn validate(self) -> Result<(), DsecError> {
        if let Self::Epsilon { maximum_regret } = self {
            if !maximum_regret.is_finite() || maximum_regret < 0.0 {
                return Err(DsecError::InvalidEpsilon(maximum_regret));
            }
        }
        Ok(())
    }
}

/// One non-dominated resource-vector point among all policies that achieve
/// the declared decision-sufficiency criterion on every possible branch.
#[derive(Clone, Debug, PartialEq)]
pub struct DsecFrontierPoint {
    /// Evaluator-only contingent policy. Never pass this tree to the candidate.
    pub policy: SequentialPolicyNode,
    /// Maximum terminal regret over every reachable leaf and compatible state.
    pub maximum_terminal_regret: f64,
    /// Maximum absolute terminal task loss over every reachable leaf.
    pub worst_case_terminal_loss: f64,
    /// Component-wise maximum resource use over all terminal paths.
    pub worst_case_resource_usage: BTreeMap<String, u64>,
    /// Exact per-leaf resource and support receipts from the sequential oracle.
    pub terminal_resource_paths: Vec<SequentialTerminalResourcePath>,
}

/// Prior-free robust DSEC frontier. An empty points vector means that no
/// admissible policy achieves the declared criterion (infeasible), not that
/// the cost is zero or that missing results are successful.
#[derive(Clone, Debug, PartialEq)]
pub struct DsecFrontier {
    pub criterion: DecisionSufficiencyCriterion,
    pub enumerated_policy_count: usize,
    pub eligible_policy_count: usize,
    pub points: Vec<DsecFrontierPoint>,
}

impl DsecFrontier {
    pub fn is_feasible(&self) -> bool {
        !self.points.is_empty()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum DsecError {
    InvalidEpsilon(f64),
    Oracle(SequentialOracleError),
    OracleDisagreement {
        dynamic_programming_loss: f64,
        exhaustive_minimum_loss: f64,
    },
    MissingDecisionLoss {
        decision_id: String,
        state_id: String,
    },
    EmptyTerminalSupport,
}

impl Display for DsecError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl Error for DsecError {}

impl From<SequentialOracleError> for DsecError {
    fn from(value: SequentialOracleError) -> Self {
        Self::Oracle(value)
    }
}

/// Compute a prior-free DSEC frontier from all bounded contingent policies.
///
/// The existing dynamic programme and independent exhaustive enumerator are
/// both run. Their best worst-case terminal loss must agree. The complete
/// policy set comes from the independent exhaustive enumerator, not from a
/// newly implemented planner. The frontier is Pareto-minimal over worst-case
/// resource vectors among policies whose every terminal leaf meets criterion.
///
/// If no policy meets the criterion, the returned frontier is explicitly
/// infeasible (empty points). Resource dimensions are never scalarized.
pub fn evaluate_prior_free_dsec(
    problem: &SequentialRobustProblem,
    criterion: DecisionSufficiencyCriterion,
) -> Result<DsecFrontier, DsecError> {
    criterion.validate()?;

    let dynamic = evaluate_sequential_robust(problem)?;
    let candidates = enumerate_sequential_policy_candidates(problem)?;
    let exhaustive_minimum_loss = candidates
        .iter()
        .map(|candidate| candidate.worst_case_terminal_loss)
        .fold(f64::INFINITY, f64::min);

    if (dynamic.worst_case_terminal_loss - exhaustive_minimum_loss).abs() > DSEC_TOLERANCE {
        return Err(DsecError::OracleDisagreement {
            dynamic_programming_loss: dynamic.worst_case_terminal_loss,
            exhaustive_minimum_loss,
        });
    }

    let enumerated_policy_count = candidates.len();
    let mut eligible = Vec::new();
    for candidate in candidates {
        let maximum_terminal_regret = maximum_terminal_regret(problem, &candidate)?;
        if maximum_terminal_regret > criterion.maximum_regret() + DSEC_TOLERANCE {
            continue;
        }
        eligible.push(to_frontier_point(candidate, maximum_terminal_regret, problem)?);
    }

    let eligible_policy_count = eligible.len();
    let dimensions: Vec<String> = problem.resource_budget.keys().cloned().collect();
    let points = pareto_minimal_points(eligible, &dimensions);

    Ok(DsecFrontier {
        criterion,
        enumerated_policy_count,
        eligible_policy_count,
        points,
    })
}

fn maximum_terminal_regret(
    problem: &SequentialRobustProblem,
    candidate: &SequentialPolicyValue,
) -> Result<f64, DsecError> {
    let mut maximum = 0.0_f64;
    for path in &candidate.terminal_resource_paths {
        if path.terminal_possible_state_ids.is_empty() {
            return Err(DsecError::EmptyTerminalSupport);
        }
        let selected_losses = problem
            .decision_loss
            .get(&path.terminal_decision_id)
            .ok_or_else(|| DsecError::MissingDecisionLoss {
                decision_id: path.terminal_decision_id.clone(),
                state_id: path.terminal_possible_state_ids[0].clone(),
            })?;

        for state_id in &path.terminal_possible_state_ids {
            let selected_loss = selected_losses.get(state_id).copied().ok_or_else(|| {
                DsecError::MissingDecisionLoss {
                    decision_id: path.terminal_decision_id.clone(),
                    state_id: state_id.clone(),
                }
            })?;
            let mut best_loss = f64::INFINITY;
            for decision_id in &problem.decision_ids {
                let loss = problem
                    .decision_loss
                    .get(decision_id)
                    .and_then(|by_state| by_state.get(state_id))
                    .copied()
                    .ok_or_else(|| DsecError::MissingDecisionLoss {
                        decision_id: decision_id.clone(),
                        state_id: state_id.clone(),
                    })?;
                best_loss = best_loss.min(loss);
            }
            maximum = maximum.max((selected_loss - best_loss).max(0.0));
        }
    }
    Ok(maximum)
}

fn to_frontier_point(
    candidate: SequentialPolicyValue,
    maximum_terminal_regret: f64,
    problem: &SequentialRobustProblem,
) -> Result<DsecFrontierPoint, DsecError> {
    let mut worst_case_resource_usage = BTreeMap::new();
    let mut worst_case_terminal_loss = 0.0_f64;
    for dimension in problem.resource_budget.keys() {
        let mut maximum = 0_u64;
        for path in &candidate.terminal_resource_paths {
            maximum = maximum.max(path.resource_usage.get(dimension).copied().unwrap_or(0));
        }
        worst_case_resource_usage.insert(dimension.clone(), maximum);
    }
    for path in &candidate.terminal_resource_paths {
        worst_case_terminal_loss = worst_case_terminal_loss.max(path.terminal_worst_case_loss);
    }
    if candidate.terminal_resource_paths.is_empty() {
        return Err(DsecError::EmptyTerminalSupport);
    }
    Ok(DsecFrontierPoint {
        policy: candidate.policy,
        maximum_terminal_regret,
        worst_case_terminal_loss,
        worst_case_resource_usage,
        terminal_resource_paths: candidate.terminal_resource_paths,
    })
}

fn resource_dominates(
    left: &BTreeMap<String, u64>,
    right: &BTreeMap<String, u64>,
    dimensions: &[String],
) -> bool {
    let mut strictly_better = false;
    for dimension in dimensions {
        let left_cost = left.get(dimension).copied().unwrap_or(u64::MAX);
        let right_cost = right.get(dimension).copied().unwrap_or(u64::MAX);
        if left_cost > right_cost {
            return false;
        }
        strictly_better |= left_cost < right_cost;
    }
    strictly_better
}

fn same_resource_vector(
    left: &BTreeMap<String, u64>,
    right: &BTreeMap<String, u64>,
    dimensions: &[String],
) -> bool {
    dimensions.iter().all(|dimension| {
        left.get(dimension).copied().unwrap_or(u64::MAX)
            == right.get(dimension).copied().unwrap_or(u64::MAX)
    })
}

fn better_same_resource_point(left: &DsecFrontierPoint, right: &DsecFrontierPoint) -> bool {
    left.maximum_terminal_regret + DSEC_TOLERANCE < right.maximum_terminal_regret
        || ((left.maximum_terminal_regret - right.maximum_terminal_regret).abs()
            <= DSEC_TOLERANCE
            && left.worst_case_terminal_loss + DSEC_TOLERANCE
                < right.worst_case_terminal_loss)
}

fn pareto_minimal_points(
    candidates: Vec<DsecFrontierPoint>,
    dimensions: &[String],
) -> Vec<DsecFrontierPoint> {
    let mut frontier: Vec<DsecFrontierPoint> = Vec::new();
    for candidate in candidates {
        let dominated = frontier.iter().any(|existing| {
            resource_dominates(
                &existing.worst_case_resource_usage,
                &candidate.worst_case_resource_usage,
                dimensions,
            ) || (same_resource_vector(
                &existing.worst_case_resource_usage,
                &candidate.worst_case_resource_usage,
                dimensions,
            ) && !better_same_resource_point(&candidate, existing))
        });
        if dominated {
            continue;
        }
        frontier.retain(|existing| {
            !resource_dominates(
                &candidate.worst_case_resource_usage,
                &existing.worst_case_resource_usage,
                dimensions,
            ) && !(same_resource_vector(
                &candidate.worst_case_resource_usage,
                &existing.worst_case_resource_usage,
                dimensions,
            ) && better_same_resource_point(&candidate, existing))
        });
        frontier.push(candidate);
    }
    frontier
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sequential::{
        SequentialAction, SequentialOutcome, SequentialProtocolState,
    };

    fn cost(experiment: u64, energy: u64) -> BTreeMap<String, u64> {
        BTreeMap::from([
            ("energy_units".to_owned(), energy),
            ("experiment_units".to_owned(), experiment),
        ])
    }

    fn world(
        state_ids: &[&str],
        decision_losses: &[(&str, &[f64])],
        actions: Vec<SequentialAction>,
        budget: BTreeMap<String, u64>,
        maximum_actions: u8,
    ) -> SequentialRobustProblem {
        let state_ids: Vec<String> = state_ids.iter().map(|id| (*id).to_owned()).collect();
        let decision_ids: Vec<String> = decision_losses
            .iter()
            .map(|(id, _)| (*id).to_owned())
            .collect();
        let decision_loss = decision_losses
            .iter()
            .map(|(decision_id, losses)| {
                (
                    (*decision_id).to_owned(),
                    state_ids
                        .iter()
                        .zip(losses.iter())
                        .map(|(state_id, loss)| (state_id.clone(), *loss))
                        .collect(),
                )
            })
            .collect();
        let protocol_states = vec![
            SequentialProtocolState {
                protocol_state_id: "initial".to_owned(),
                legal_action_ids: actions.iter().map(|action| action.action_id.clone()).collect(),
            },
            SequentialProtocolState {
                protocol_state_id: "terminal".to_owned(),
                legal_action_ids: Vec::new(),
            },
        ];
        SequentialRobustProblem {
            state_ids,
            decision_ids,
            decision_loss,
            maximum_worst_case_loss: 1.0,
            initial_protocol_state_id: "initial".to_owned(),
            protocol_states,
            actions,
            resource_budget: budget,
            current_step: 0,
            decision_deadline_step: 8,
            maximum_actions,
        }
    }

    fn perfect_probe(id: &str, resource_costs: BTreeMap<String, u64>) -> SequentialAction {
        SequentialAction {
            action_id: id.to_owned(),
            resource_costs,
            result_delay_steps: 1,
            outcomes: vec![
                SequentialOutcome {
                    outcome_id: "observed-east".to_owned(),
                    possible_state_ids: vec!["east".to_owned()],
                    next_protocol_state_id: "terminal".to_owned(),
                },
                SequentialOutcome {
                    outcome_id: "observed-north".to_owned(),
                    possible_state_ids: vec!["north".to_owned()],
                    next_protocol_state_id: "terminal".to_owned(),
                },
            ],
        }
    }

    #[test]
    fn action_equivalent_mechanisms_require_zero_probes() {
        let problem = world(
            &["mechanism_a", "mechanism_c"],
            &[("safe", &[0.0, 0.0]), ("other", &[1.0, 1.0])],
            Vec::new(),
            cost(4, 4),
            0,
        );
        let frontier = evaluate_prior_free_dsec(&problem, DecisionSufficiencyCriterion::Exact)
            .expect("exact action-equivalent frontier");
        assert!(frontier.is_feasible());
        assert_eq!(frontier.eligible_policy_count, 1);
        assert_eq!(frontier.points.len(), 1);
        assert_eq!(frontier.points[0].worst_case_resource_usage, cost(0, 0));
        assert_eq!(frontier.points[0].maximum_terminal_regret, 0.0);
    }

    #[test]
    fn decision_sensitive_pair_requires_a_disambiguating_intervention() {
        let problem = world(
            &["east", "north"],
            &[("choose_east", &[0.0, 1.0]), ("choose_north", &[1.0, 0.0])],
            vec![perfect_probe("reveal_gate", cost(1, 2))],
            cost(2, 3),
            1,
        );
        let frontier = evaluate_prior_free_dsec(&problem, DecisionSufficiencyCriterion::Exact)
            .expect("decision-sensitive DSEC");
        assert!(frontier.is_feasible());
        assert_eq!(frontier.eligible_policy_count, 1);
        assert_eq!(frontier.points.len(), 1);
        assert_eq!(frontier.points[0].worst_case_resource_usage, cost(1, 2));
        assert_eq!(frontier.points[0].maximum_terminal_regret, 0.0);
    }

    #[test]
    fn equal_minimax_tie_does_not_hide_a_common_optimal_terminal_action() {
        let problem = world(
            &["state_0", "state_1"],
            &[("a_decoy", &[0.5, 0.5]), ("z_common", &[0.0, 0.5])],
            Vec::new(),
            cost(0, 0),
            0,
        );
        // The minimax selector uses the lexicographic tie-break and picks
        // a_decoy. DSEC must retain z_common as another valid terminal action.
        let minimax = evaluate_sequential_robust(&problem).expect("minimax reference");
        assert!(matches!(
            &minimax.policy,
            SequentialPolicyNode::Stop { decision_id, .. } if decision_id == "a_decoy"
        ));
        let frontier = evaluate_prior_free_dsec(&problem, DecisionSufficiencyCriterion::Exact)
            .expect("DSEC should retain all terminal alternatives");
        assert!(frontier.is_feasible());
        assert_eq!(frontier.points[0].maximum_terminal_regret, 0.0);
        assert_eq!(frontier.points[0].worst_case_resource_usage, cost(0, 0));
        assert!(matches!(
            &frontier.points[0].policy,
            SequentialPolicyNode::Stop { decision_id, .. } if decision_id == "z_common"
        ));
    }

    #[test]
    fn epsilon_sufficiency_can_stop_earlier_than_exact_sufficiency() {
        let problem = world(
            &["east", "north"],
            &[("choose_east", &[0.0, 1.0]), ("choose_north", &[1.0, 0.0])],
            vec![perfect_probe("reveal_gate", cost(1, 2))],
            cost(2, 3),
            1,
        );
        let exact = evaluate_prior_free_dsec(&problem, DecisionSufficiencyCriterion::Exact)
            .expect("exact frontier");
        let epsilon = evaluate_prior_free_dsec(
            &problem,
            DecisionSufficiencyCriterion::Epsilon {
                maximum_regret: 2.0,
            },
        )
        .expect("epsilon frontier");
        assert_eq!(exact.points[0].worst_case_resource_usage, cost(1, 2));
        assert_eq!(epsilon.points[0].worst_case_resource_usage, cost(0, 0));
    }

    #[test]
    fn negative_or_non_finite_epsilon_is_rejected() {
        let problem = world(
            &["state_0"],
            &[("decision", &[0.0])],
            Vec::new(),
            cost(0, 0),
            0,
        );
        assert!(matches!(
            evaluate_prior_free_dsec(
                &problem,
                DecisionSufficiencyCriterion::Epsilon {
                    maximum_regret: -0.1
                }
            ),
            Err(DsecError::InvalidEpsilon(_))
        ));
        assert!(matches!(
            evaluate_prior_free_dsec(
                &problem,
                DecisionSufficiencyCriterion::Epsilon {
                    maximum_regret: f64::INFINITY
                }
            ),
            Err(DsecError::InvalidEpsilon(_))
        ));
        assert!(matches!(
            evaluate_prior_free_dsec(
                &problem,
                DecisionSufficiencyCriterion::Epsilon {
                    maximum_regret: f64::NAN
                }
            ),
            Err(DsecError::InvalidEpsilon(_))
        ));
    }

    #[test]
    fn resource_vector_frontier_preserves_incomparable_interventions() {
        let problem = world(
            &["east", "north"],
            &[("choose_east", &[0.0, 1.0]), ("choose_north", &[1.0, 0.0])],
            vec![
                perfect_probe("low_energy", cost(1, 2)),
                perfect_probe("low_experiments", cost(2, 1)),
            ],
            cost(3, 3),
            1,
        );
        let frontier = evaluate_prior_free_dsec(&problem, DecisionSufficiencyCriterion::Exact)
            .expect("resource-vector frontier");
        assert_eq!(frontier.points.len(), 2);
        let usages: Vec<_> = frontier
            .points
            .iter()
            .map(|point| point.worst_case_resource_usage.clone())
            .collect();
        assert!(usages.contains(&cost(1, 2)));
        assert!(usages.contains(&cost(2, 1)));
    }

    #[test]
    fn infeasible_sufficiency_is_explicit_not_a_zero_cost_result() {
        let problem = world(
            &["east", "north"],
            &[("choose_east", &[0.0, 1.0]), ("choose_north", &[1.0, 0.0])],
            Vec::new(),
            cost(0, 0),
            0,
        );
        let frontier = evaluate_prior_free_dsec(&problem, DecisionSufficiencyCriterion::Exact)
            .expect("well-formed but decision-insufficient problem");
        assert!(!frontier.is_feasible());
        assert!(frontier.points.is_empty());
        assert_eq!(frontier.enumerated_policy_count, 2);
        assert_eq!(frontier.eligible_policy_count, 0);
    }
}
