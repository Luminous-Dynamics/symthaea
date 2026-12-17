//! Exact Bayesian finite-horizon sequential experiment-policy reference.
//!
//! This module is deliberately separate from `sequential.rs`, which is a
//! prior-free set-valued minimax oracle. Here, callers must supply a normalized
//! prior and calibrated outcome likelihoods. The result is exact only for the
//! finite state/action/outcome model supplied to the evaluator.
//!
//! This evaluator does not execute experiments, authorize actions, or establish
//! that the supplied prior/likelihood model is scientifically adequate. The
//! declared hidden state must include shared latent noise/calibration factors
//! needed to make the per-action likelihoods valid; residual cross-action
//! dependence must not be silently treated as conditional independence. Keep
//! evaluator-only priors, likelihoods and losses outside candidate-facing state.

use std::collections::BTreeSet;
use std::error::Error;
use std::fmt::{self, Display, Formatter};

const PROBABILITY_TOLERANCE: f64 = 1.0e-9;
const MAX_STATES: usize = 64;
const MAX_DECISIONS: usize = 32;
const MAX_ACTIONS: usize = 32;
const MAX_PROTOCOL_STATES: usize = 128;
const MAX_OUTCOMES_PER_ACTION: usize = 64;
const MAX_RESOURCE_DIMENSIONS: usize = 8;
const MAX_ACTION_STEPS: u8 = 12;
const MAX_SEARCH_NODES: usize = 100_000;
const MAX_TERMINAL_PATHS: usize = 20_000;

/// Finite Bayesian decision world for exact sequential policy evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct BayesianSequentialProblem {
    pub state_ids: Vec<String>,
    pub decision_ids: Vec<String>,
    /// Complete decision_loss[decision_id][state_id] table, with losses in [0, 1].
    pub decision_loss: std::collections::BTreeMap<String, std::collections::BTreeMap<String, f64>>,
    /// P(state) at the root. This prior is evaluator-side model input.
    pub prior_by_state: std::collections::BTreeMap<String, f64>,
    pub initial_protocol_state_id: String,
    pub protocol_states: Vec<BayesianProtocolState>,
    pub actions: Vec<BayesianAction>,
    /// Independent, caller-declared resource dimensions. They are never
    /// scalarized into decision loss.
    pub resource_budget: std::collections::BTreeMap<String, u64>,
    pub current_step: u64,
    pub decision_deadline_step: u64,
    pub maximum_actions: u8,
}

/// Public history state that controls which actions are legally available.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BayesianProtocolState {
    pub protocol_state_id: String,
    pub legal_action_ids: Vec<String>,
}

/// A measurement or experiment with conditional outcome likelihoods.
#[derive(Clone, Debug, PartialEq)]
pub struct BayesianAction {
    pub action_id: String,
    pub resource_costs: std::collections::BTreeMap<String, u64>,
    pub result_delay_steps: u64,
    pub outcomes: Vec<BayesianOutcome>,
}

/// P(outcome | hidden state, action), plus the next public protocol state.
/// Likelihoods are supplied for every declared state and must sum to one
/// across outcomes separately for each state. Shared latent noise or
/// calibration factors must be represented in the hidden state (or a richer
/// joint outcome model); do not multiply marginal likelihoods for correlated
/// measurements as though they were conditionally independent.
#[derive(Clone, Debug, PartialEq)]
pub struct BayesianOutcome {
    pub outcome_id: String,
    pub likelihood_by_state: std::collections::BTreeMap<String, f64>,
    pub next_protocol_state_id: String,
}

/// Evaluator-side contingent policy. Stop is always available and selects one
/// caller-declared terminal decision. A Probe node has one continuation for
/// every outcome with positive probability under the current posterior.
#[derive(Clone, Debug, PartialEq)]
pub enum BayesianPolicyNode {
    Stop {
        decision_id: String,
        expected_terminal_loss: f64,
    },
    Probe {
        action_id: String,
        expected_terminal_loss: f64,
        branches: Vec<BayesianPolicyBranch>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct BayesianPolicyBranch {
    pub outcome_id: String,
    pub outcome_probability: f64,
    /// Evaluator-only posterior. Never expose this field to a blind candidate.
    pub posterior_by_state: std::collections::BTreeMap<String, f64>,
    pub next_protocol_state_id: String,
    pub continuation: Box<BayesianPolicyNode>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BayesianPathStep {
    pub action_id: String,
    pub outcome_id: String,
    pub outcome_probability: f64,
}

/// Exact evaluator-side resource and decision record for a terminal policy
/// branch. The probability is the product of conditional outcome probabilities
/// along that branch; the resource vector is not collapsed into a scalar.
#[derive(Clone, Debug, PartialEq)]
pub struct BayesianTerminalPath {
    pub steps: Vec<BayesianPathStep>,
    pub path_probability: f64,
    pub terminal_posterior_by_state: std::collections::BTreeMap<String, f64>,
    pub terminal_decision_id: String,
    pub terminal_expected_loss: f64,
    pub resource_usage: std::collections::BTreeMap<String, u64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BayesianSequentialResult {
    pub no_acquisition_bayes_risk: f64,
    pub expected_terminal_loss: f64,
    /// Gross EVSI before experiment cost. Costs remain in the resource vector.
    pub gross_evsi: f64,
    pub policy: BayesianPolicyNode,
    pub terminal_paths: Vec<BayesianTerminalPath>,
    pub expected_resource_usage: std::collections::BTreeMap<String, f64>,
    pub search_nodes_evaluated: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub enum BayesianOracleError {
    EmptySet(&'static str),
    TooMany(&'static str, usize),
    EmptyIdentifier(&'static str),
    DuplicateIdentifier(&'static str, String),
    UnknownIdentifier(&'static str, String),
    InvalidProbability(String, f64),
    ProbabilityNotNormalized(String, String, f64),
    InvalidLoss(String, String, f64),
    MissingValue(&'static str, String, String),
    ResourceDimensionsMismatch(String),
    InvalidDeadline,
    HorizonTooLarge(u8),
    SearchLimitExceeded,
    PathLimitExceeded,
    ResourceOverflow,
    NumericalFailure(&'static str),
}

impl Display for BayesianOracleError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl Error for BayesianOracleError {}

#[derive(Clone, Debug)]
struct InternalSolution {
    expected_loss: f64,
    policy: BayesianPolicyNode,
    terminal_paths: Vec<BayesianTerminalPath>,
}

fn near_one(value: f64) -> bool {
    (value - 1.0).abs() <= PROBABILITY_TOLERANCE
}

fn valid_probability(field: String, value: f64) -> Result<(), BayesianOracleError> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(BayesianOracleError::InvalidProbability(field, value));
    }
    Ok(())
}

fn unique_ids<'a>(
    field: &'static str,
    ids: impl Iterator<Item = &'a String>,
) -> Result<BTreeSet<&'a str>, BayesianOracleError> {
    let mut seen = BTreeSet::new();
    for id in ids {
        if id.trim().is_empty() {
            return Err(BayesianOracleError::EmptyIdentifier(field));
        }
        if !seen.insert(id.as_str()) {
            return Err(BayesianOracleError::DuplicateIdentifier(field, id.clone()));
        }
    }
    Ok(seen)
}

impl BayesianSequentialProblem {
    pub fn validate(&self) -> Result<(), BayesianOracleError> {
        if self.state_ids.is_empty() {
            return Err(BayesianOracleError::EmptySet("state"));
        }
        if self.state_ids.len() > MAX_STATES {
            return Err(BayesianOracleError::TooMany("state", self.state_ids.len()));
        }
        if self.decision_ids.is_empty() {
            return Err(BayesianOracleError::EmptySet("decision"));
        }
        if self.decision_ids.len() > MAX_DECISIONS {
            return Err(BayesianOracleError::TooMany(
                "decision",
                self.decision_ids.len(),
            ));
        }
        if self.actions.len() > MAX_ACTIONS {
            return Err(BayesianOracleError::TooMany("action", self.actions.len()));
        }
        if self.protocol_states.is_empty() {
            return Err(BayesianOracleError::EmptySet("protocol state"));
        }
        if self.protocol_states.len() > MAX_PROTOCOL_STATES {
            return Err(BayesianOracleError::TooMany(
                "protocol state",
                self.protocol_states.len(),
            ));
        }
        if self.resource_budget.is_empty() || self.resource_budget.len() > MAX_RESOURCE_DIMENSIONS {
            return Err(BayesianOracleError::TooMany(
                "resource dimension",
                self.resource_budget.len(),
            ));
        }
        if self.maximum_actions > MAX_ACTION_STEPS {
            return Err(BayesianOracleError::HorizonTooLarge(self.maximum_actions));
        }
        if self.current_step > self.decision_deadline_step {
            return Err(BayesianOracleError::InvalidDeadline);
        }

        unique_ids("state", self.state_ids.iter())?;
        unique_ids("decision", self.decision_ids.iter())?;
        let protocols = unique_ids(
            "protocol state",
            self.protocol_states
                .iter()
                .map(|item| &item.protocol_state_id),
        )?;
        let actions = unique_ids("action", self.actions.iter().map(|item| &item.action_id))?;

        if !protocols.contains(self.initial_protocol_state_id.as_str()) {
            return Err(BayesianOracleError::UnknownIdentifier(
                "initial protocol state",
                self.initial_protocol_state_id.clone(),
            ));
        }

        if self.prior_by_state.len() != self.state_ids.len() {
            return Err(BayesianOracleError::MissingValue(
                "prior",
                "state".to_owned(),
                "incomplete prior map".to_owned(),
            ));
        }
        let mut prior_total = 0.0;
        for state_id in &self.state_ids {
            let probability = self.prior_by_state.get(state_id).copied().ok_or_else(|| {
                BayesianOracleError::MissingValue(
                    "prior",
                    state_id.clone(),
                    "probability".to_owned(),
                )
            })?;
            valid_probability(format!("prior.{state_id}"), probability)?;
            prior_total += probability;
        }
        if !near_one(prior_total) {
            return Err(BayesianOracleError::ProbabilityNotNormalized(
                "prior".to_owned(),
                "all states".to_owned(),
                prior_total,
            ));
        }

        if self.decision_loss.len() != self.decision_ids.len() {
            return Err(BayesianOracleError::MissingValue(
                "decision loss",
                "decision".to_owned(),
                "incomplete decision table".to_owned(),
            ));
        }
        for decision_id in &self.decision_ids {
            let losses = self.decision_loss.get(decision_id).ok_or_else(|| {
                BayesianOracleError::MissingValue(
                    "decision loss",
                    decision_id.clone(),
                    "state map".to_owned(),
                )
            })?;
            if losses.len() != self.state_ids.len() {
                return Err(BayesianOracleError::MissingValue(
                    "decision loss",
                    decision_id.clone(),
                    "incomplete state map".to_owned(),
                ));
            }
            for state_id in &self.state_ids {
                let loss = losses.get(state_id).copied().ok_or_else(|| {
                    BayesianOracleError::MissingValue(
                        "decision loss",
                        decision_id.clone(),
                        state_id.clone(),
                    )
                })?;
                if !loss.is_finite() || !(0.0..=1.0).contains(&loss) {
                    return Err(BayesianOracleError::InvalidLoss(
                        decision_id.clone(),
                        state_id.clone(),
                        loss,
                    ));
                }
            }
        }

        for dimension in self.resource_budget.keys() {
            if dimension.trim().is_empty() {
                return Err(BayesianOracleError::EmptyIdentifier("resource dimension"));
            }
        }

        for protocol in &self.protocol_states {
            let legal = unique_ids("legal action", protocol.legal_action_ids.iter())?;
            for action_id in legal {
                if !actions.contains(action_id) {
                    return Err(BayesianOracleError::UnknownIdentifier(
                        "legal action",
                        action_id.to_owned(),
                    ));
                }
            }
        }

        for action in &self.actions {
            if action.resource_costs.len() != self.resource_budget.len()
                || self
                    .resource_budget
                    .keys()
                    .any(|dimension| !action.resource_costs.contains_key(dimension))
            {
                return Err(BayesianOracleError::ResourceDimensionsMismatch(
                    action.action_id.clone(),
                ));
            }
            if action.outcomes.is_empty() || action.outcomes.len() > MAX_OUTCOMES_PER_ACTION {
                return Err(BayesianOracleError::TooMany(
                    "outcome",
                    action.outcomes.len(),
                ));
            }
            unique_ids(
                "outcome",
                action.outcomes.iter().map(|outcome| &outcome.outcome_id),
            )?;
            for outcome in &action.outcomes {
                if !protocols.contains(outcome.next_protocol_state_id.as_str()) {
                    return Err(BayesianOracleError::UnknownIdentifier(
                        "next protocol state",
                        outcome.next_protocol_state_id.clone(),
                    ));
                }
                if outcome.likelihood_by_state.len() != self.state_ids.len() {
                    return Err(BayesianOracleError::MissingValue(
                        "outcome likelihood",
                        action.action_id.clone(),
                        "incomplete state map".to_owned(),
                    ));
                }
                for state_id in &self.state_ids {
                    let value = outcome
                        .likelihood_by_state
                        .get(state_id)
                        .copied()
                        .ok_or_else(|| {
                            BayesianOracleError::MissingValue(
                                "outcome likelihood",
                                outcome.outcome_id.clone(),
                                state_id.clone(),
                            )
                        })?;
                    valid_probability(
                        format!("{}.{}.{}", action.action_id, outcome.outcome_id, state_id),
                        value,
                    )?;
                }
            }
            for state_id in &self.state_ids {
                let mass: f64 = action
                    .outcomes
                    .iter()
                    .map(|outcome| outcome.likelihood_by_state[state_id])
                    .sum();
                if !near_one(mass) {
                    return Err(BayesianOracleError::ProbabilityNotNormalized(
                        action.action_id.clone(),
                        state_id.clone(),
                        mass,
                    ));
                }
            }
        }
        Ok(())
    }
}

fn terminal_decision(
    problem: &BayesianSequentialProblem,
    posterior: &std::collections::BTreeMap<String, f64>,
) -> Result<(String, f64), BayesianOracleError> {
    let mut best: Option<(String, f64)> = None;
    let mut decision_ids = problem.decision_ids.clone();
    decision_ids.sort();
    for decision_id in decision_ids {
        let losses = problem.decision_loss.get(&decision_id).ok_or_else(|| {
            BayesianOracleError::MissingValue(
                "decision loss",
                decision_id.clone(),
                "state map".to_owned(),
            )
        })?;
        let mut expected = 0.0;
        for state_id in &problem.state_ids {
            let probability = posterior.get(state_id).copied().unwrap_or(0.0);
            let loss = losses.get(state_id).copied().ok_or_else(|| {
                BayesianOracleError::MissingValue(
                    "decision loss",
                    decision_id.clone(),
                    state_id.clone(),
                )
            })?;
            expected += probability * loss;
        }
        if best.as_ref().is_none_or(|(_, current)| expected < *current) {
            best = Some((decision_id, expected));
        }
    }
    best.ok_or(BayesianOracleError::EmptySet("terminal decision"))
}

fn subtract_resources(
    remaining: &std::collections::BTreeMap<String, u64>,
    cost: &std::collections::BTreeMap<String, u64>,
) -> Option<std::collections::BTreeMap<String, u64>> {
    let mut next = remaining.clone();
    for (dimension, amount) in cost {
        let available = next.get_mut(dimension)?;
        if *available < *amount {
            return None;
        }
        *available -= *amount;
    }
    Some(next)
}

fn add_resources(
    usage: &mut std::collections::BTreeMap<String, u64>,
    cost: &std::collections::BTreeMap<String, u64>,
) -> Result<(), BayesianOracleError> {
    for (dimension, amount) in cost {
        let entry = usage
            .get_mut(dimension)
            .ok_or(BayesianOracleError::ResourceOverflow)?;
        *entry = entry
            .checked_add(*amount)
            .ok_or(BayesianOracleError::ResourceOverflow)?;
    }
    Ok(())
}

fn posterior_for_outcome(
    problem: &BayesianSequentialProblem,
    prior: &std::collections::BTreeMap<String, f64>,
    outcome: &BayesianOutcome,
) -> Result<(f64, std::collections::BTreeMap<String, f64>), BayesianOracleError> {
    let mut joint = std::collections::BTreeMap::new();
    let mut marginal = 0.0;
    for state_id in &problem.state_ids {
        let prior_probability = prior.get(state_id).copied().unwrap_or(0.0);
        let likelihood = outcome
            .likelihood_by_state
            .get(state_id)
            .copied()
            .ok_or_else(|| {
                BayesianOracleError::MissingValue(
                    "outcome likelihood",
                    outcome.outcome_id.clone(),
                    state_id.clone(),
                )
            })?;
        let value = prior_probability * likelihood;
        joint.insert(state_id.clone(), value);
        marginal += value;
    }
    if !marginal.is_finite() || marginal < 0.0 {
        return Err(BayesianOracleError::NumericalFailure(
            "outcome marginal probability is invalid",
        ));
    }
    if marginal <= 0.0 {
        return Ok((
            0.0,
            problem
                .state_ids
                .iter()
                .map(|id| (id.clone(), 0.0))
                .collect(),
        ));
    }
    let mut posterior = std::collections::BTreeMap::new();
    for state_id in &problem.state_ids {
        posterior.insert(state_id.clone(), joint[state_id] / marginal);
    }
    let mass: f64 = posterior.values().sum();
    if !near_one(mass) {
        return Err(BayesianOracleError::NumericalFailure(
            "posterior probability mass is not normalized",
        ));
    }
    Ok((marginal, posterior))
}

fn zero_resources(problem: &BayesianSequentialProblem) -> std::collections::BTreeMap<String, u64> {
    problem
        .resource_budget
        .keys()
        .map(|dimension| (dimension.clone(), 0))
        .collect()
}

fn stop_solution(
    problem: &BayesianSequentialProblem,
    posterior: &std::collections::BTreeMap<String, f64>,
) -> Result<InternalSolution, BayesianOracleError> {
    let (decision_id, expected_loss) = terminal_decision(problem, posterior)?;
    let path = BayesianTerminalPath {
        steps: Vec::new(),
        path_probability: 1.0,
        terminal_posterior_by_state: posterior.clone(),
        terminal_decision_id: decision_id.clone(),
        terminal_expected_loss: expected_loss,
        resource_usage: zero_resources(problem),
    };
    Ok(InternalSolution {
        expected_loss,
        policy: BayesianPolicyNode::Stop {
            decision_id,
            expected_terminal_loss: expected_loss,
        },
        terminal_paths: vec![path],
    })
}

fn solve_node(
    problem: &BayesianSequentialProblem,
    posterior: &std::collections::BTreeMap<String, f64>,
    protocol_state_id: &str,
    remaining_resources: &std::collections::BTreeMap<String, u64>,
    current_step: u64,
    actions_left: u8,
    search_nodes: &mut usize,
) -> Result<InternalSolution, BayesianOracleError> {
    *search_nodes = search_nodes.saturating_add(1);
    if *search_nodes > MAX_SEARCH_NODES {
        return Err(BayesianOracleError::SearchLimitExceeded);
    }
    let mut best = stop_solution(problem, posterior)?;
    if actions_left == 0 {
        return Ok(best);
    }

    let protocol = problem
        .protocol_states
        .iter()
        .find(|state| state.protocol_state_id == protocol_state_id)
        .ok_or_else(|| {
            BayesianOracleError::UnknownIdentifier("protocol state", protocol_state_id.to_owned())
        })?;
    let mut legal_action_ids = protocol.legal_action_ids.clone();
    legal_action_ids.sort();

    for action_id in legal_action_ids {
        let action = problem
            .actions
            .iter()
            .find(|candidate| candidate.action_id == action_id)
            .ok_or_else(|| BayesianOracleError::UnknownIdentifier("action", action_id.clone()))?;
        let Some(next_resources) = subtract_resources(remaining_resources, &action.resource_costs)
        else {
            continue;
        };
        let Some(next_step) = current_step.checked_add(action.result_delay_steps) else {
            continue;
        };
        if next_step > problem.decision_deadline_step {
            continue;
        }

        let mut outcomes = action.outcomes.iter().collect::<Vec<_>>();
        outcomes.sort_by(|left, right| left.outcome_id.cmp(&right.outcome_id));
        let mut branches = Vec::new();
        let mut terminal_paths = Vec::new();
        let mut expected_loss = 0.0;
        let mut outcome_mass = 0.0;

        for outcome in outcomes {
            let (probability, child_posterior) =
                posterior_for_outcome(problem, posterior, outcome)?;
            if probability <= 0.0 {
                continue;
            }
            outcome_mass += probability;
            let child = solve_node(
                problem,
                &child_posterior,
                &outcome.next_protocol_state_id,
                &next_resources,
                next_step,
                actions_left - 1,
                search_nodes,
            )?;
            expected_loss += probability * child.expected_loss;
            branches.push(BayesianPolicyBranch {
                outcome_id: outcome.outcome_id.clone(),
                outcome_probability: probability,
                posterior_by_state: child_posterior,
                next_protocol_state_id: outcome.next_protocol_state_id.clone(),
                continuation: Box::new(child.policy),
            });
            for mut path in child.terminal_paths {
                path.path_probability *= probability;
                path.steps.insert(
                    0,
                    BayesianPathStep {
                        action_id: action.action_id.clone(),
                        outcome_id: outcome.outcome_id.clone(),
                        outcome_probability: probability,
                    },
                );
                add_resources(&mut path.resource_usage, &action.resource_costs)?;
                terminal_paths.push(path);
                if terminal_paths.len() > MAX_TERMINAL_PATHS {
                    return Err(BayesianOracleError::PathLimitExceeded);
                }
            }
        }
        if branches.is_empty() || !near_one(outcome_mass) {
            return Err(BayesianOracleError::NumericalFailure(
                "positive-probability outcomes do not sum to one under the current posterior",
            ));
        }
        // Stopping wins exact ties: an unnecessary zero-value experiment is not
        // selected merely to produce a longer trace. Sorted action IDs provide
        // deterministic tie-breaking among strictly improving actions.
        if expected_loss < best.expected_loss {
            best = InternalSolution {
                expected_loss,
                policy: BayesianPolicyNode::Probe {
                    action_id: action.action_id.clone(),
                    expected_terminal_loss: expected_loss,
                    branches,
                },
                terminal_paths,
            };
        }
    }
    Ok(best)
}

/// Evaluate the exact finite-horizon Bayesian sequential policy over the
/// caller-supplied finite prior/likelihood model.
///
/// The objective minimizes expected terminal task loss. Gross EVSI is the
/// no-acquisition Bayes risk minus the best sequential expected terminal loss.
/// Experiment resources are enforced component-wise and reported separately;
/// they are not silently subtracted from task loss.
pub fn evaluate_bayesian_sequential(
    problem: &BayesianSequentialProblem,
) -> Result<BayesianSequentialResult, BayesianOracleError> {
    problem.validate()?;
    let no_acquisition = stop_solution(problem, &problem.prior_by_state)?;
    let mut search_nodes = 0;
    let solution = solve_node(
        problem,
        &problem.prior_by_state,
        &problem.initial_protocol_state_id,
        &problem.resource_budget,
        problem.current_step,
        problem.maximum_actions,
        &mut search_nodes,
    )?;
    let gross_evsi = no_acquisition.expected_loss - solution.expected_loss;
    if !gross_evsi.is_finite() || gross_evsi < -PROBABILITY_TOLERANCE {
        return Err(BayesianOracleError::NumericalFailure(
            "information acquisition increased optimal expected terminal loss",
        ));
    }
    let path_mass: f64 = solution
        .terminal_paths
        .iter()
        .map(|path| path.path_probability)
        .sum();
    if !near_one(path_mass) {
        return Err(BayesianOracleError::NumericalFailure(
            "terminal policy path probabilities do not sum to one",
        ));
    }
    let mut expected_resource_usage = std::collections::BTreeMap::new();
    for dimension in problem.resource_budget.keys() {
        let expected: f64 = solution
            .terminal_paths
            .iter()
            .map(|path| {
                path.path_probability
                    * path.resource_usage.get(dimension).copied().unwrap_or(0) as f64
            })
            .sum();
        expected_resource_usage.insert(dimension.clone(), expected);
    }
    Ok(BayesianSequentialResult {
        no_acquisition_bayes_risk: no_acquisition.expected_loss,
        expected_terminal_loss: solution.expected_loss,
        gross_evsi: gross_evsi.max(0.0),
        policy: solution.policy,
        terminal_paths: solution.terminal_paths,
        expected_resource_usage,
        search_nodes_evaluated: search_nodes,
    })}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn map(values: &[(&str, f64)]) -> BTreeMap<String, f64> {
        values
            .iter()
            .map(|(key, value)| ((*key).to_owned(), *value))
            .collect()
    }

    fn resource(values: &[(&str, u64)]) -> BTreeMap<String, u64> {
        values
            .iter()
            .map(|(key, value)| ((*key).to_owned(), *value))
            .collect()
    }

    fn one_step_problem() -> BayesianSequentialProblem {
        BayesianSequentialProblem {
            state_ids: vec!["h0".to_owned(), "h1".to_owned()],
            decision_ids: vec!["d0".to_owned(), "d1".to_owned()],
            decision_loss: BTreeMap::from([
                ("d0".to_owned(), map(&[("h0", 0.0), ("h1", 1.0)])),
                ("d1".to_owned(), map(&[("h0", 1.0), ("h1", 0.0)])),
            ]),
            prior_by_state: map(&[("h0", 0.5), ("h1", 0.5)]),
            initial_protocol_state_id: "root".to_owned(),
            protocol_states: vec![
                BayesianProtocolState {
                    protocol_state_id: "root".to_owned(),
                    legal_action_ids: vec!["test".to_owned()],
                },
                BayesianProtocolState {
                    protocol_state_id: "done".to_owned(),
                    legal_action_ids: Vec::new(),
                },
            ],
            actions: vec![BayesianAction {
                action_id: "test".to_owned(),
                resource_costs: resource(&[("experiments", 1), ("compute", 2)]),
                result_delay_steps: 1,
                outcomes: vec![
                    BayesianOutcome {
                        outcome_id: "negative".to_owned(),
                        likelihood_by_state: map(&[("h0", 0.1), ("h1", 0.8)]),
                        next_protocol_state_id: "done".to_owned(),
                    },
                    BayesianOutcome {
                        outcome_id: "positive".to_owned(),
                        likelihood_by_state: map(&[("h0", 0.9), ("h1", 0.2)]),
                        next_protocol_state_id: "done".to_owned(),
                    },
                ],
            }],
            resource_budget: resource(&[("experiments", 1), ("compute", 2)]),
            current_step: 0,
            decision_deadline_step: 1,
            maximum_actions: 1,
        }
    }

    #[test]
    fn one_step_evsi_matches_analytic_known_answer() {
        let result = evaluate_bayesian_sequential(&one_step_problem()).unwrap();
        assert!((result.no_acquisition_bayes_risk - 0.5).abs() < 1.0e-10);
        assert!((result.expected_terminal_loss - 0.15).abs() < 1.0e-10);
        assert!((result.gross_evsi - 0.35).abs() < 1.0e-10);
        assert_eq!(result.terminal_paths.len(), 2);
        assert!(
            (result
                .terminal_paths
                .iter()
                .map(|p| p.path_probability)
                .sum::<f64>()
                - 1.0)
                .abs()
                < 1.0e-10
        );
        assert!((result.expected_resource_usage["experiments"] - 1.0).abs() < 1.0e-10);
        assert!((result.expected_resource_usage["compute"] - 2.0).abs() < 1.0e-10);
    }

    #[test]
    fn high_entropy_nuisance_action_is_not_selected_when_decision_is_unchanged() {
        let mut problem = one_step_problem();
        problem.decision_loss = BTreeMap::from([
            ("d0".to_owned(), map(&[("h0", 0.0), ("h1", 0.0)])),
            ("d1".to_owned(), map(&[("h0", 1.0), ("h1", 1.0)])),
        ]);
        let result = evaluate_bayesian_sequential(&problem).unwrap();
        assert_eq!(result.gross_evsi, 0.0);
        assert!(matches!(result.policy, BayesianPolicyNode::Stop { .. }));
        assert_eq!(result.terminal_paths[0].steps.len(), 0);
        assert_eq!(result.expected_resource_usage["experiments"], 0.0);
    }

    #[test]
    fn invalid_prior_mass_is_rejected() {
        let mut problem = one_step_problem();
        problem.prior_by_state.insert("h0".to_owned(), 0.7);
        assert!(matches!(
            evaluate_bayesian_sequential(&problem),
            Err(BayesianOracleError::ProbabilityNotNormalized(_, _, _))
        ));
    }

    #[test]
    fn invalid_likelihood_mass_is_rejected() {
        let mut problem = one_step_problem();
        problem.actions[0].outcomes[0]
            .likelihood_by_state
            .insert("h1".to_owned(), 0.7);
        assert!(matches!(
            evaluate_bayesian_sequential(&problem),
            Err(BayesianOracleError::ProbabilityNotNormalized(_, _, _))
        ));
    }

    #[test]
    fn deadline_and_resource_budget_can_force_stopping() {
        let mut problem = one_step_problem();
        problem.resource_budget.insert("experiments".to_owned(), 0);
        problem.actions[0]
            .resource_costs
            .insert("experiments".to_owned(), 1);
        let result = evaluate_bayesian_sequential(&problem).unwrap();
        assert_eq!(result.expected_terminal_loss, 0.5);
        assert!(matches!(result.policy, BayesianPolicyNode::Stop { .. }));
        assert_eq!(result.expected_resource_usage["experiments"], 0.0);
    }

    #[test]
    fn terminal_decision_ties_are_lexicographic_and_deterministic() {
        let mut problem = one_step_problem();
        problem.decision_ids.reverse();
        problem
            .decision_loss
            .insert("d0".to_owned(), map(&[("h0", 0.25), ("h1", 0.25)]));
        problem
            .decision_loss
            .insert("d1".to_owned(), map(&[("h0", 0.25), ("h1", 0.25)]));
        problem.actions[0].outcomes = vec![BayesianOutcome {
            outcome_id: "only".to_owned(),
            likelihood_by_state: map(&[("h0", 1.0), ("h1", 1.0)]),
            next_protocol_state_id: "root".to_owned(),
        }];
        let result = evaluate_bayesian_sequential(&problem).unwrap();
        assert!(matches!(
            result.policy,
            BayesianPolicyNode::Stop { ref decision_id, .. } if decision_id == "d0"
        ));
    }

    #[test]
    fn policy_is_exactly_cross_checked_by_independent_one_step_enumeration() {
        let problem = one_step_problem();
        let dynamic = evaluate_bayesian_sequential(&problem).unwrap();
        // Independent exhaustive enumeration of every admissible one-step tree:
        // STOP, and each legal action followed by every possible terminal decision.
        let mut exhaustive_best = f64::INFINITY;
        let mut decision_ids = problem.decision_ids.clone();
        decision_ids.sort();
        for decision_id in &decision_ids {
            let losses = &problem.decision_loss[decision_id];
            let loss = problem
                .state_ids
                .iter()
                .map(|state| problem.prior_by_state[state] * losses[state])
                .sum::<f64>();
            exhaustive_best = exhaustive_best.min(loss);
        }
        for action in &problem.actions {
            if !problem.protocol_states[0]
                .legal_action_ids
                .contains(&action.action_id)
            {
                continue;
            }
            if action.result_delay_steps > problem.decision_deadline_step
                || action
                    .resource_costs
                    .iter()
                    .any(|(key, value)| *value > problem.resource_budget[key])
            {
                continue;
            }
            let mut expected = 0.0;
            for outcome in &action.outcomes {
                let mut joint = BTreeMap::new();
                let mut marginal = 0.0;
                for state in &problem.state_ids {
                    let mass = problem.prior_by_state[state] * outcome.likelihood_by_state[state];
                    joint.insert(state.clone(), mass);
                    marginal += mass;
                }
                if marginal <= 0.0 {
                    continue;
                }
                for value in joint.values_mut() {
                    *value /= marginal;
                }
                let child_loss = decision_ids
                    .iter()
                    .map(|decision| {
                        problem
                            .state_ids
                            .iter()
                            .map(|state| joint[state] * problem.decision_loss[decision][state])
                            .sum::<f64>()
                    })
                    .fold(f64::INFINITY, f64::min);
                expected += marginal * child_loss;
            }
            exhaustive_best = exhaustive_best.min(expected);
        }
        assert!((dynamic.expected_terminal_loss - exhaustive_best).abs() < 1.0e-10);
    }

    fn branch_unlock_problem() -> BayesianSequentialProblem {
        let states = vec![
            "s00".to_owned(),
            "s01".to_owned(),
            "s10".to_owned(),
            "s11".to_owned(),
        ];
        let decisions = states.clone();
        let mut decision_loss = BTreeMap::new();
        for decision in &decisions {
            let mut row = BTreeMap::new();
            for state in &states {
                row.insert(state.clone(), if decision == state { 0.0 } else { 1.0 });
            }
            decision_loss.insert(decision.clone(), row);
        }
        let likelihood = |values: &[(&str, f64)]| map(values);
        BayesianSequentialProblem {
            state_ids: states,
            decision_ids: decisions,
            decision_loss,
            prior_by_state: likelihood(&[
                ("s00", 0.25),
                ("s01", 0.25),
                ("s10", 0.25),
                ("s11", 0.25),
            ]),
            initial_protocol_state_id: "root".to_owned(),
            protocol_states: vec![
                BayesianProtocolState {
                    protocol_state_id: "root".to_owned(),
                    legal_action_ids: vec!["B".to_owned()],
                },
                BayesianProtocolState {
                    protocol_state_id: "after0".to_owned(),
                    legal_action_ids: vec!["C0".to_owned()],
                },
                BayesianProtocolState {
                    protocol_state_id: "after1".to_owned(),
                    legal_action_ids: vec!["C1".to_owned()],
                },
                BayesianProtocolState {
                    protocol_state_id: "done".to_owned(),
                    legal_action_ids: Vec::new(),
                },
            ],
            actions: vec![
                BayesianAction {
                    action_id: "B".to_owned(),
                    resource_costs: resource(&[("experiments", 1), ("compute", 0)]),
                    result_delay_steps: 1,
                    outcomes: vec![
                        BayesianOutcome {
                            outcome_id: "b0".to_owned(),
                            likelihood_by_state: likelihood(&[
                                ("s00", 1.0),
                                ("s01", 1.0),
                                ("s10", 0.0),
                                ("s11", 0.0),
                            ]),
                            next_protocol_state_id: "after0".to_owned(),
                        },
                        BayesianOutcome {
                            outcome_id: "b1".to_owned(),
                            likelihood_by_state: likelihood(&[
                                ("s00", 0.0),
                                ("s01", 0.0),
                                ("s10", 1.0),
                                ("s11", 1.0),
                            ]),
                            next_protocol_state_id: "after1".to_owned(),
                        },
                    ],
                },
                BayesianAction {
                    action_id: "C0".to_owned(),
                    resource_costs: resource(&[("experiments", 1), ("compute", 0)]),
                    result_delay_steps: 1,
                    outcomes: vec![
                        BayesianOutcome {
                            outcome_id: "c00".to_owned(),
                            likelihood_by_state: likelihood(&[
                                ("s00", 1.0),
                                ("s01", 0.0),
                                ("s10", 1.0),
                                ("s11", 0.0),
                            ]),
                            next_protocol_state_id: "done".to_owned(),
                        },
                        BayesianOutcome {
                            outcome_id: "c01".to_owned(),
                            likelihood_by_state: likelihood(&[
                                ("s00", 0.0),
                                ("s01", 1.0),
                                ("s10", 0.0),
                                ("s11", 1.0),
                            ]),
                            next_protocol_state_id: "done".to_owned(),
                        },
                    ],
                },
                BayesianAction {
                    action_id: "C1".to_owned(),
                    resource_costs: resource(&[("experiments", 1), ("compute", 1)]),
                    result_delay_steps: 1,
                    outcomes: vec![
                        BayesianOutcome {
                            outcome_id: "c10".to_owned(),
                            likelihood_by_state: likelihood(&[
                                ("s00", 1.0),
                                ("s01", 0.0),
                                ("s10", 1.0),
                                ("s11", 0.0),
                            ]),
                            next_protocol_state_id: "done".to_owned(),
                        },
                        BayesianOutcome {
                            outcome_id: "c11".to_owned(),
                            likelihood_by_state: likelihood(&[
                                ("s00", 0.0),
                                ("s01", 1.0),
                                ("s10", 0.0),
                                ("s11", 1.0),
                            ]),
                            next_protocol_state_id: "done".to_owned(),
                        },
                    ],
                },
            ],
            resource_budget: resource(&[("experiments", 2), ("compute", 1)]),
            current_step: 0,
            decision_deadline_step: 2,
            maximum_actions: 2,
        }
    }

    // Independent exhaustive policy-tree evaluator for tiny test worlds.
    // It enumerates all stop choices and the Cartesian product of child policy
    // values for every possible public outcome. It does not call the production
    // DP, posterior, terminal-risk, resource or feasibility helpers.
    fn exhaustive_policy_values(
        problem: &BayesianSequentialProblem,
        belief: &BTreeMap<String, f64>,
        protocol_id: &str,
        resources: &BTreeMap<String, u64>,
        step: u64,
        actions_left: u8,
    ) -> Vec<f64> {
        let mut values = Vec::new();
        for decision_id in &problem.decision_ids {
            let mut loss = 0.0;
            for state_id in &problem.state_ids {
                loss += belief[state_id] * problem.decision_loss[decision_id][state_id];
            }
            values.push(loss);
        }
        if actions_left == 0 {
            return values;
        }

        let Some(protocol) = problem
            .protocol_states
            .iter()
            .find(|state| state.protocol_state_id == protocol_id)
        else {
            return values;
        };
        let mut legal_ids = protocol.legal_action_ids.clone();
        legal_ids.sort();
        for action_id in legal_ids {
            let Some(action) = problem
                .actions
                .iter()
                .find(|item| item.action_id == action_id)
            else {
                continue;
            };
            let mut next_resources = resources.clone();
            let mut affordable = true;
            for (dimension, cost) in &action.resource_costs {
                let Some(remaining) = next_resources.get_mut(dimension) else {
                    affordable = false;
                    break;
                };
                if *remaining < *cost {
                    affordable = false;
                    break;
                }
                *remaining -= *cost;
            }
            if !affordable {
                continue;
            }
            let Some(next_step) = step.checked_add(action.result_delay_steps) else {
                continue;
            };
            if next_step > problem.decision_deadline_step {
                continue;
            }

            let mut branch_choices: Vec<(f64, Vec<f64>)> = Vec::new();
            let mut action_outcome_mass = 0.0;
            for outcome in &action.outcomes {
                let mut joint = BTreeMap::new();
                let mut marginal = 0.0;
                for state_id in &problem.state_ids {
                    let mass = belief[state_id] * outcome.likelihood_by_state[state_id];
                    joint.insert(state_id.clone(), mass);
                    marginal += mass;
                }
                if marginal <= 0.0 {
                    continue;
                }
                action_outcome_mass += marginal;
                let posterior: BTreeMap<String, f64> = joint
                    .into_iter()
                    .map(|(state, mass)| (state, mass / marginal))
                    .collect();
                let child_values = exhaustive_policy_values(
                    problem,
                    &posterior,
                    &outcome.next_protocol_state_id,
                    &next_resources,
                    next_step,
                    actions_left - 1,
                );
                branch_choices.push((marginal, child_values));
            }
            if !near_one(action_outcome_mass) || branch_choices.is_empty() {
                continue;
            }

            // Enumerate the Cartesian product of all branch-continuation choices.
            let mut combined_values = vec![0.0];
            for (outcome_probability, child_values) in branch_choices {
                let mut next_values = Vec::new();
                for partial in &combined_values {
                    for child_value in &child_values {
                        next_values.push(partial + outcome_probability * child_value);
                    }
                }
                combined_values = next_values;
            }
            values.extend(combined_values);
        }
        values
    }

    #[test]
    fn two_stage_branch_unlock_policy_matches_exact_known_answer() {
        let problem = branch_unlock_problem();
        let result = evaluate_bayesian_sequential(&problem).unwrap();
        // Independent hand enumeration: B reveals the high bit; exactly one of
        // C0/C1 is then legal and reveals the low bit. The four terminal states
        // each have probability 1/4 and are identified without error.
        assert!((result.no_acquisition_bayes_risk - 0.75).abs() < 1.0e-10);
        assert!(result.expected_terminal_loss.abs() < 1.0e-10);
        assert!((result.gross_evsi - 0.75).abs() < 1.0e-10);
        assert_eq!(result.terminal_paths.len(), 4);
        assert!((result.expected_resource_usage["experiments"] - 2.0).abs() < 1.0e-10);
        assert!((result.expected_resource_usage["compute"] - 0.5).abs() < 1.0e-10);
        let exhaustive_values = exhaustive_policy_values(
            &problem,
            &problem.prior_by_state,
            &problem.initial_protocol_state_id,
            &problem.resource_budget,
            problem.current_step,
            problem.maximum_actions,
        );
        let exhaustive_best = exhaustive_values
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        assert!((result.expected_terminal_loss - exhaustive_best).abs() < 1.0e-10);
        let BayesianPolicyNode::Probe {
            action_id,
            branches,
            ..
        } = &result.policy
        else {
            panic!("expected branch-unlock root probe");
        };
        assert_eq!(action_id, "B");
        assert_eq!(branches.len(), 2);
        assert!(branches.iter().any(|branch| {
            branch.outcome_id == "b0"
                && matches!(branch.continuation.as_ref(), BayesianPolicyNode::Probe { action_id, .. } if action_id == "C0")
        }));
        assert!(branches.iter().any(|branch| {
            branch.outcome_id == "b1"
                && matches!(branch.continuation.as_ref(), BayesianPolicyNode::Probe { action_id, .. } if action_id == "C1")
        }));
    }

    #[test]
    fn delayed_follow_up_that_misses_deadline_is_not_selected() {
        let mut problem = branch_unlock_problem();
        problem.decision_deadline_step = 1;
        let result = evaluate_bayesian_sequential(&problem).unwrap();
        assert!((result.expected_terminal_loss - 0.5).abs() < 1.0e-10);
        let BayesianPolicyNode::Probe {
            action_id,
            branches,
            ..
        } = &result.policy
        else {
            panic!(
                "the first action still has value even though its follow-up misses the deadline"
            );
        };
        assert_eq!(action_id, "B");
        assert_eq!(branches.len(), 2);
        assert!(branches.iter().all(|branch| {
            matches!(
                branch.continuation.as_ref(),
                BayesianPolicyNode::Stop { .. }
            )
        }));
        assert!((result.expected_resource_usage["experiments"] - 1.0).abs() < 1.0e-10);
    }

}
