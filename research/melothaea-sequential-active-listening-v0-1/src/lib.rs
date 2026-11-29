#![forbid(unsafe_code)]

//! Finite-horizon decision-value planner for sequential measurement.
//!
//! The planner emits hypothetical policy branches. The `runtime` module is a
//! separate receipt-bound state machine: it accepts actual observations only
//! after exact source/action/support/model/cost checks, then updates once and
//! replans. Neither layer decodes audio or establishes perceptual truth.

pub mod runtime;

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

const MAX_HYPOTHESES: usize = 6;
const MAX_DECISIONS: usize = 4;
const MAX_ACTIONS: usize = 6;
const MAX_OUTCOMES: usize = 4;
const MAX_STEPS: u8 = 4;
const EPS: f64 = 1.0e-12;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProblemV1 {
    pub schema_version: String,
    pub task_id: String,
    pub hypotheses: Vec<HypothesisV1>,
    pub decisions: Vec<DecisionV1>,
    pub losses: Vec<LossEntryV1>,
    pub actions: Vec<ActionV1>,
    pub cost_penalty: f64,
    pub resource_budget: f64,
    pub max_steps: u8,
    pub cost_profile_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HypothesisV1 {
    pub hypothesis_id: String,
    pub prior: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionV1 {
    pub decision_id: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LossEntryV1 {
    pub decision_id: String,
    pub hypothesis_id: String,
    pub loss: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActionV1 {
    pub action_id: String,
    pub cost: f64,
    pub likelihood_model_sha256: String,
    pub outcomes: Vec<OutcomeV1>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutcomeV1 {
    pub outcome_id: String,
    pub likelihoods: Vec<LikelihoodV1>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LikelihoodV1 {
    pub hypothesis_id: String,
    pub probability: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PlanNodeV1 {
    Stop {
        decision_id: String,
        expected_decision_risk: f64,
        expected_total_cost: f64,
        objective: f64,
        worst_case_path_cost: f64,
    },
    Measure {
        action_id: String,
        immediate_cost: f64,
        outcome_branches: Vec<OutcomeBranchV1>,
        expected_decision_risk: f64,
        expected_total_cost: f64,
        objective: f64,
        worst_case_path_cost: f64,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutcomeBranchV1 {
    pub outcome_id: String,
    pub predicted_probability: f64,
    pub continuation: Box<PlanNodeV1>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanReportV1 {
    pub schema_version: String,
    pub task_id: String,
    pub plan: PlanNodeV1,
    pub terminal_stop_objective: f64,
    pub expected_decision_risk: f64,
    pub expected_total_cost: f64,
    pub objective: f64,
    pub worst_case_path_cost: f64,
    pub resource_budget: f64,
    pub cost_penalty: f64,
    pub lookahead_steps: u8,
    pub selected_action_count: usize,
    pub claim_boundary: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlannerError {
    InvalidSchema,
    InvalidIdentifier(&'static str),
    InvalidDigest(&'static str),
    DuplicateIdentifier(&'static str),
    InvalidPrior,
    InvalidLoss,
    InvalidLikelihood,
    IncompleteLossMatrix,
    IncompleteLikelihoodTable,
    InvalidCost,
    InvalidBudget,
    InvalidHorizon,
    ResourceLimit,
}

impl fmt::Display for PlannerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSchema => write!(f, "unsupported sequential active listening schema"),
            Self::InvalidIdentifier(field) => write!(f, "{field} must not be empty"),
            Self::InvalidDigest(field) => write!(f, "{field} must be lowercase SHA-256"),
            Self::DuplicateIdentifier(field) => write!(f, "duplicate {field}"),
            Self::InvalidPrior => write!(
                f,
                "prior probabilities must be finite, non-negative and sum to one"
            ),
            Self::InvalidLoss => write!(f, "losses must be finite and non-negative"),
            Self::InvalidLikelihood => write!(
                f,
                "likelihood probabilities must be finite and within [0, 1]"
            ),
            Self::IncompleteLossMatrix => write!(
                f,
                "every decision/hypothesis loss pair must occur exactly once"
            ),
            Self::IncompleteLikelihoodTable => write!(
                f,
                "each action outcome must provide every hypothesis once and outcomes must normalize"
            ),
            Self::InvalidCost => write!(
                f,
                "cost and cost penalty must be finite and strictly positive"
            ),
            Self::InvalidBudget => {
                write!(f, "resource budget must be finite and strictly positive")
            }
            Self::InvalidHorizon => {
                write!(f, "lookahead horizon is outside the bounded v0.1 domain")
            }
            Self::ResourceLimit => write!(f, "problem exceeds the bounded v0.1 search limits"),
        }
    }
}

impl Error for PlannerError {}

#[derive(Debug, Clone)]
struct CanonicalProblem {
    task_id: String,
    decisions: Vec<String>,
    prior: Vec<f64>,
    loss: Vec<Vec<f64>>,
    actions: Vec<CanonicalAction>,
    lambda: f64,
    budget: f64,
    max_steps: u8,
}

#[derive(Debug, Clone)]
struct CanonicalAction {
    id: String,
    cost: f64,
    outcomes: Vec<CanonicalOutcome>,
}

#[derive(Debug, Clone)]
struct CanonicalOutcome {
    id: String,
    likelihoods: Vec<f64>,
}

#[derive(Debug, Clone)]
struct Solution {
    node: PlanNodeV1,
    risk: f64,
    cost: f64,
    objective: f64,
    worst_path_cost: f64,
    selected_actions: usize,
}

fn check_id(value: &str, field: &'static str) -> Result<(), PlannerError> {
    if value.trim().is_empty() {
        Err(PlannerError::InvalidIdentifier(field))
    } else {
        Ok(())
    }
}

fn check_digest(value: &str, field: &'static str) -> Result<(), PlannerError> {
    if value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        Ok(())
    } else {
        Err(PlannerError::InvalidDigest(field))
    }
}

fn unique<'a>(
    values: impl IntoIterator<Item = &'a str>,
    field: &'static str,
) -> Result<BTreeSet<&'a str>, PlannerError> {
    let mut seen = BTreeSet::new();
    for value in values {
        check_id(value, field)?;
        if !seen.insert(value) {
            return Err(PlannerError::DuplicateIdentifier(field));
        }
    }
    Ok(seen)
}

fn canonicalize(problem: &ProblemV1) -> Result<CanonicalProblem, PlannerError> {
    if problem.schema_version != "mel-hear-018-sequential-active-listening-v0.1" {
        return Err(PlannerError::InvalidSchema);
    }
    check_id(&problem.task_id, "task_id")?;
    check_digest(&problem.cost_profile_sha256, "cost_profile_sha256")?;
    if problem.hypotheses.len() < 2
        || problem.hypotheses.len() > MAX_HYPOTHESES
        || problem.decisions.is_empty()
        || problem.decisions.len() > MAX_DECISIONS
        || problem.actions.is_empty()
        || problem.actions.len() > MAX_ACTIONS
    {
        return Err(PlannerError::ResourceLimit);
    }
    if problem.max_steps == 0 || problem.max_steps > MAX_STEPS {
        return Err(PlannerError::InvalidHorizon);
    }
    if !problem.cost_penalty.is_finite() || problem.cost_penalty <= 0.0 {
        return Err(PlannerError::InvalidCost);
    }
    if !problem.resource_budget.is_finite() || problem.resource_budget <= 0.0 {
        return Err(PlannerError::InvalidBudget);
    }

    unique(
        problem.hypotheses.iter().map(|x| x.hypothesis_id.as_str()),
        "hypothesis_id",
    )?;
    unique(
        problem.decisions.iter().map(|x| x.decision_id.as_str()),
        "decision_id",
    )?;
    unique(
        problem.actions.iter().map(|x| x.action_id.as_str()),
        "action_id",
    )?;

    let mut hypotheses: Vec<_> = problem.hypotheses.iter().collect();
    hypotheses.sort_by(|a, b| a.hypothesis_id.cmp(&b.hypothesis_id));
    let hypothesis_ids: Vec<String> = hypotheses.iter().map(|x| x.hypothesis_id.clone()).collect();
    let prior: Vec<f64> = hypotheses.iter().map(|x| x.prior).collect();
    if prior.iter().any(|p| !p.is_finite() || *p < 0.0)
        || (prior.iter().sum::<f64>() - 1.0).abs() > EPS
    {
        return Err(PlannerError::InvalidPrior);
    }

    let mut decisions: Vec<_> = problem
        .decisions
        .iter()
        .map(|x| x.decision_id.clone())
        .collect();
    decisions.sort();

    let mut loss_map = BTreeMap::new();
    for entry in &problem.losses {
        check_id(&entry.decision_id, "loss.decision_id")?;
        check_id(&entry.hypothesis_id, "loss.hypothesis_id")?;
        if !entry.loss.is_finite() || entry.loss < 0.0 {
            return Err(PlannerError::InvalidLoss);
        }
        if !decisions.contains(&entry.decision_id) || !hypothesis_ids.contains(&entry.hypothesis_id)
        {
            return Err(PlannerError::IncompleteLossMatrix);
        }
        if loss_map
            .insert(
                (entry.decision_id.clone(), entry.hypothesis_id.clone()),
                entry.loss,
            )
            .is_some()
        {
            return Err(PlannerError::DuplicateIdentifier("loss_pair"));
        }
    }
    if loss_map.len() != decisions.len() * hypothesis_ids.len() {
        return Err(PlannerError::IncompleteLossMatrix);
    }
    let loss: Vec<Vec<f64>> = decisions
        .iter()
        .map(|decision| {
            hypothesis_ids
                .iter()
                .map(|hypothesis| loss_map[&(decision.clone(), hypothesis.clone())])
                .collect()
        })
        .collect();

    let mut actions = Vec::new();
    for action in &problem.actions {
        check_digest(&action.likelihood_model_sha256, "likelihood_model_sha256")?;
        if !action.cost.is_finite() || action.cost <= 0.0 {
            return Err(PlannerError::InvalidCost);
        }
        if action.outcomes.is_empty() || action.outcomes.len() > MAX_OUTCOMES {
            return Err(PlannerError::ResourceLimit);
        }
        unique(
            action.outcomes.iter().map(|x| x.outcome_id.as_str()),
            "outcome_id",
        )?;

        let mut canonical_outcomes = Vec::new();
        for outcome in &action.outcomes {
            unique(
                outcome.likelihoods.iter().map(|x| x.hypothesis_id.as_str()),
                "likelihood.hypothesis_id",
            )?;
            if outcome.likelihoods.len() != hypothesis_ids.len() {
                return Err(PlannerError::IncompleteLikelihoodTable);
            }
            let likelihood_map: BTreeMap<_, _> = outcome
                .likelihoods
                .iter()
                .map(|entry| {
                    if !entry.probability.is_finite() || !(0.0..=1.0).contains(&entry.probability) {
                        return Err(PlannerError::InvalidLikelihood);
                    }
                    Ok((entry.hypothesis_id.as_str(), entry.probability))
                })
                .collect::<Result<_, PlannerError>>()?;
            if likelihood_map.len() != hypothesis_ids.len()
                || hypothesis_ids
                    .iter()
                    .any(|id| !likelihood_map.contains_key(id.as_str()))
            {
                return Err(PlannerError::IncompleteLikelihoodTable);
            }
            canonical_outcomes.push(CanonicalOutcome {
                id: outcome.outcome_id.clone(),
                likelihoods: hypothesis_ids
                    .iter()
                    .map(|id| likelihood_map[id.as_str()])
                    .collect(),
            });
        }
        canonical_outcomes.sort_by(|a, b| a.id.cmp(&b.id));
        for (index, _hypothesis_id) in hypothesis_ids.iter().enumerate() {
            let total: f64 = canonical_outcomes
                .iter()
                .map(|outcome| outcome.likelihoods[index])
                .sum();
            if (total - 1.0).abs() > EPS {
                return Err(PlannerError::IncompleteLikelihoodTable);
            }
        }
        actions.push(CanonicalAction {
            id: action.action_id.clone(),
            cost: action.cost,
            outcomes: canonical_outcomes,
        });
    }
    actions.sort_by(|a, b| a.id.cmp(&b.id));

    Ok(CanonicalProblem {
        task_id: problem.task_id.clone(),
        decisions,
        prior,
        loss,
        actions,
        lambda: problem.cost_penalty,
        budget: problem.resource_budget,
        max_steps: problem.max_steps,
    })
}

fn terminal_decision(problem: &CanonicalProblem, belief: &[f64]) -> (String, f64) {
    let mut best_decision = String::new();
    let mut best_risk = f64::INFINITY;
    for (decision_index, decision_id) in problem.decisions.iter().enumerate() {
        let risk: f64 = belief
            .iter()
            .zip(&problem.loss[decision_index])
            .map(|(probability, loss)| probability * loss)
            .sum();
        if risk < best_risk - EPS
            || ((risk - best_risk).abs() <= EPS
                && (best_decision.is_empty() || decision_id < &best_decision))
        {
            best_risk = risk;
            best_decision = decision_id.clone();
        }
    }
    (best_decision, best_risk)
}

fn solve(
    problem: &CanonicalProblem,
    belief: &[f64],
    used_actions: u64,
    remaining_budget: f64,
    steps_left: u8,
) -> Solution {
    let (decision_id, stop_risk) = terminal_decision(problem, belief);
    let stop = Solution {
        node: PlanNodeV1::Stop {
            decision_id,
            expected_decision_risk: stop_risk,
            expected_total_cost: 0.0,
            objective: stop_risk,
            worst_case_path_cost: 0.0,
        },
        risk: stop_risk,
        cost: 0.0,
        objective: stop_risk,
        worst_path_cost: 0.0,
        selected_actions: 0,
    };
    if steps_left == 0 {
        return stop;
    }

    let mut best = stop;
    for (action_index, action) in problem.actions.iter().enumerate() {
        if used_actions & (1_u64 << action_index) != 0 || action.cost > remaining_budget + EPS {
            continue;
        }
        let mut branches = Vec::new();
        let mut expected_risk = 0.0;
        let mut expected_future_cost = 0.0;
        let mut worst_future_cost = 0.0;
        let mut selected_actions = 1;
        let mut has_positive_outcome = false;

        for outcome in &action.outcomes {
            let outcome_probability: f64 = belief
                .iter()
                .zip(&outcome.likelihoods)
                .map(|(prior, likelihood)| prior * likelihood)
                .sum();
            if outcome_probability <= 0.0 {
                continue;
            }
            has_positive_outcome = true;
            let posterior: Vec<f64> = belief
                .iter()
                .zip(&outcome.likelihoods)
                .map(|(prior, likelihood)| prior * likelihood / outcome_probability)
                .collect();
            let continuation = solve(
                problem,
                &posterior,
                used_actions | (1_u64 << action_index),
                (remaining_budget - action.cost).max(0.0),
                steps_left - 1,
            );
            expected_risk += outcome_probability * continuation.risk;
            expected_future_cost += outcome_probability * continuation.cost;
            worst_future_cost = worst_future_cost.max(continuation.worst_path_cost);
            selected_actions = selected_actions.max(1 + continuation.selected_actions);
            branches.push(OutcomeBranchV1 {
                outcome_id: outcome.id.clone(),
                predicted_probability: outcome_probability,
                continuation: Box::new(continuation.node),
            });
        }
        if !has_positive_outcome {
            continue;
        }

        let total_expected_cost = action.cost + expected_future_cost;
        let objective = expected_risk + problem.lambda * total_expected_cost;
        let worst_path_cost = action.cost + worst_future_cost;
        if worst_path_cost > remaining_budget + EPS {
            continue;
        }

        if objective < best.objective - EPS {
            best = Solution {
                node: PlanNodeV1::Measure {
                    action_id: action.id.clone(),
                    immediate_cost: action.cost,
                    outcome_branches: branches,
                    expected_decision_risk: expected_risk,
                    expected_total_cost: total_expected_cost,
                    objective,
                    worst_case_path_cost,
                },
                risk: expected_risk,
                cost: total_expected_cost,
                objective,
                worst_path_cost,
                selected_actions,
            };
        }
    }
    best
}

/// Compute a finite-horizon measurement policy over the supplied finite
/// hypothesis set. Hypothetical branches are planning contingencies only,
/// never observations; a runtime adapter must replan after receipted evidence.
pub fn plan(problem: &ProblemV1) -> Result<PlanReportV1, PlannerError> {
    let mut canonical = canonicalize(problem)?;
    let (_, terminal_risk) = terminal_decision(&canonical, &canonical.prior);
    let solution = solve(
        &canonical,
        &canonical.prior,
        0,
        canonical.budget,
        canonical.max_steps,
    );
    Ok(PlanReportV1 {
        schema_version: "mel-hear-018-plan-report-v0.1".to_owned(),
        task_id: canonical.task_id.clone(),
        plan: solution.node,
        terminal_stop_objective: terminal_risk,
        expected_decision_risk: solution.risk,
        expected_total_cost: solution.cost,
        objective: solution.objective,
        worst_case_path_cost: solution.worst_path_cost,
        resource_budget: canonical.budget,
        cost_penalty: canonical.lambda,
        lookahead_steps: canonical.max_steps,
        selected_action_count: solution.selected_actions,
        claim_boundary: "The plan is conditional on supplied hypotheses, likelihoods, costs and finite horizon. Outcome branches are hypothetical, not observations. No likelihood calibration or global optimality is claimed.".to_owned(),
    })
}

/// Compare with the one-step myopic policy by forcing a one-action horizon.
pub fn plan_one_step(problem: &ProblemV1) -> Result<PlanReportV1, PlannerError> {
    let mut one_step = problem.clone();
    one_step.max_steps = 1;
    plan(&one_step)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn fixture() -> ProblemV1 {
        serde_json::from_str(include_str!(
            "../../../benchmarks/mel/fixtures/mel-hear-018-xor-complementary-probes-v0-1.json"
        ))
        .expect("XOR fixture must deserialize")
    }

    fn is_measure(node: &PlanNodeV1) -> Option<&str> {
        match node {
            PlanNodeV1::Measure { action_id, .. } => Some(action_id.as_str()),
            PlanNodeV1::Stop { .. } => None,
        }
    }

    #[test]
    fn xor_one_step_stops_but_two_step_plan_uses_complementary_probes() {
        let problem = fixture();
        let myopic = plan_one_step(&problem).unwrap();
        assert!(is_measure(&myopic.plan).is_none());
        assert!((myopic.expected_decision_risk - 0.5).abs() < EPS);
        assert_eq!(myopic.expected_total_cost, 0.0);

        let lookahead = plan(&problem).unwrap();
        assert_eq!(is_measure(&lookahead.plan), Some("probe_A_bit1"));
        assert!((lookahead.expected_decision_risk - 0.0).abs() < EPS);
        assert!((lookahead.expected_total_cost - 2.0).abs() < EPS);
        assert!((lookahead.objective - 0.2).abs() < EPS);
        assert!((lookahead.worst_case_path_cost - 2.0).abs() < EPS);
        assert_eq!(lookahead.selected_action_count, 2);
    }

    #[test]
    fn action_hypothesis_and_outcome_input_order_do_not_change_policy() {
        let mut problem = fixture();
        let original = plan(&problem).unwrap();
        problem.hypotheses.reverse();
        problem.actions.reverse();
        problem.decisions.reverse();
        problem.losses.reverse();
        for action in &mut problem.actions {
            action.outcomes.reverse();
            for outcome in &mut action.outcomes {
                outcome.likelihoods.reverse();
            }
        }
        let permuted = plan(&problem).unwrap();
        assert_eq!(original.plan, permuted.plan);
        assert_eq!(
            original.expected_decision_risk,
            permuted.expected_decision_risk
        );
        assert_eq!(original.expected_total_cost, permuted.expected_total_cost);
    }

    #[test]
    fn redundant_second_probe_is_not_selected() {
        let mut problem = fixture();
        problem.task_id = "redundant-probe-control".to_owned();
        for (index, hypothesis) in problem.hypotheses.iter().enumerate() {
            let bit1 = if hypothesis.hypothesis_id.ends_with("00")
                || hypothesis.hypothesis_id.ends_with("01")
            {
                0
            } else {
                1
            };
            let decision = if bit1 == 0 { "xor_0" } else { "xor_1" };
            let other = if bit1 == 0 { "xor_1" } else { "xor_0" };
            let _ = index;
            for loss in &mut problem.losses {
                if loss.hypothesis_id == hypothesis.hypothesis_id {
                    loss.loss = if loss.decision_id == decision {
                        0.0
                    } else if loss.decision_id == other {
                        1.0
                    } else {
                        1.0
                    };
                }
            }
        }
        problem.actions[1] = problem.actions[0].clone();
        problem.actions[1].action_id = "probe_A_duplicate".to_owned();
        let result = plan(&problem).unwrap();
        assert_eq!(result.selected_action_count, 1);
        assert_eq!(result.expected_decision_risk, 0.0);
        assert_eq!(result.expected_total_cost, 1.0);
    }

    #[test]
    fn expensive_perfect_measurement_loses_to_cheap_imperfect_measurement() {
        let mut problem = fixture();
        problem.task_id = "cost-trap".to_owned();
        problem.hypotheses = vec![
            HypothesisV1 {
                hypothesis_id: "no".to_owned(),
                prior: 0.5,
            },
            HypothesisV1 {
                hypothesis_id: "yes".to_owned(),
                prior: 0.5,
            },
        ];
        problem.decisions = vec![
            DecisionV1 {
                decision_id: "no".to_owned(),
            },
            DecisionV1 {
                decision_id: "yes".to_owned(),
            },
        ];
        problem.losses = vec![
            LossEntryV1 {
                decision_id: "no".to_owned(),
                hypothesis_id: "no".to_owned(),
                loss: 0.0,
            },
            LossEntryV1 {
                decision_id: "no".to_owned(),
                hypothesis_id: "yes".to_owned(),
                loss: 1.0,
            },
            LossEntryV1 {
                decision_id: "yes".to_owned(),
                hypothesis_id: "no".to_owned(),
                loss: 1.0,
            },
            LossEntryV1 {
                decision_id: "yes".to_owned(),
                hypothesis_id: "yes".to_owned(),
                loss: 0.0,
            },
        ];
        let make_action = |id: &str, cost: f64, accuracy: f64| ActionV1 {
            action_id: id.to_owned(),
            cost,
            likelihood_model_sha256: "dd".repeat(32),
            outcomes: vec![
                OutcomeV1 {
                    outcome_id: "no".to_owned(),
                    likelihoods: vec![
                        LikelihoodV1 {
                            hypothesis_id: "no".to_owned(),
                            probability: accuracy,
                        },
                        LikelihoodV1 {
                            hypothesis_id: "yes".to_owned(),
                            probability: 1.0 - accuracy,
                        },
                    ],
                },
                OutcomeV1 {
                    outcome_id: "yes".to_owned(),
                    likelihoods: vec![
                        LikelihoodV1 {
                            hypothesis_id: "no".to_owned(),
                            probability: 1.0 - accuracy,
                        },
                        LikelihoodV1 {
                            hypothesis_id: "yes".to_owned(),
                            probability: accuracy,
                        },
                    ],
                },
            ],
        };
        problem.actions = vec![
            make_action("expensive-perfect", 10.0, 1.0),
            make_action("cheap-90", 1.0, 0.9),
        ];
        problem.resource_budget = 10.0;
        problem.max_steps = 1;
        let result = plan(&problem).unwrap();
        assert_eq!(is_measure(&result.plan), Some("cheap-90"));
        assert!((result.expected_decision_risk - 0.1).abs() < EPS);
        assert!((result.objective - 0.2).abs() < EPS);
    }

    #[test]
    fn hard_budget_rejects_over_budget_action() {
        let mut problem = fixture();
        problem.actions[0].cost = 3.0;
        problem.resource_budget = 1.0;
        let result = plan(&problem).unwrap();
        assert!(is_measure(&result.plan).is_none());
        assert!(result.worst_case_path_cost <= result.resource_budget + EPS);
    }

    #[test]
    fn malformed_action_likelihood_distribution_rejects() {
        let mut problem = fixture();
        problem.actions[0].outcomes[0].likelihoods[0].probability = 0.2;
        assert_eq!(plan(&problem), Err(PlannerError::IncompleteLikelihoodTable));
    }

    #[test]
    fn invalid_action_digest_rejects() {
        let mut problem = fixture();
        problem.actions[0].likelihood_model_sha256 = "not-a-digest".to_owned();
        assert_eq!(
            plan(&problem),
            Err(PlannerError::InvalidDigest("likelihood_model_sha256"))
        );
    }

    #[test]
    fn repeated_action_is_not_used() {
        let mut problem = fixture();
        problem.actions[0].action_id = "same".to_owned();
        problem.actions[1].action_id = "same".to_owned();
        assert_eq!(
            plan(&problem),
            Err(PlannerError::DuplicateIdentifier("action_id"))
        );
    }

    #[test]
    fn unknown_json_fields_reject_during_deserialization() {
        let mut value: Value = serde_json::from_str(include_str!(
            "../../../benchmarks/mel/fixtures/mel-hear-018-xor-complementary-probes-v0-1.json"
        ))
        .unwrap();
        value["future_outcome_leak"] = Value::Bool(true);
        assert!(serde_json::from_value::<ProblemV1>(value).is_err());
    }
}
