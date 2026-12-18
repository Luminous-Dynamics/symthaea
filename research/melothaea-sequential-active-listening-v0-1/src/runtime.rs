#![allow(clippy::too_many_arguments)]

//! Receipt-bound execution of the MEL-HEAR-018 hypothetical policy tree.
//!
//! The planner proposes actions. This module only advances a live session after
//! an independently materialized observation receipt matches the exact current
//! plan, source, action, support, model and cost profile. It does not decode or
//! hash audio bytes; the host must recompute those digests before constructing
//! an observation receipt and persist session transitions monotonically.

use crate::{ActionV1, PlanNodeV1, PlanReportV1, ProblemV1, plan};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

const EPS: f64 = 1.0e-12;
const CONTRACT_SCHEMA: &str = "mel-hear-018-execution-contract-v0.1";
const SESSION_SCHEMA: &str = "mel-hear-018-execution-session-v0.1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionContractV1 {
    pub schema_version: String,
    pub source_audio_sha256: String,
    pub source_sample_count: u64,
    pub sample_rate_hz: u32,
    pub channel_count: u16,
    pub action_bindings: Vec<ActionBindingV1>,
    pub problem: ProblemV1,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActionBindingV1 {
    pub action_id: String,
    pub implementation_sha256: String,
    pub configuration_sha256: String,
    /// Exact half-open sample interval authorized for this action in v0.1.
    pub support_start_sample: u64,
    pub support_end_sample: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObservationReceiptV1 {
    pub receipt_id: String,
    pub session_id: String,
    pub step_index: u8,
    pub task_id: String,
    pub source_audio_sha256: String,
    pub action_id: String,
    pub action_implementation_sha256: String,
    pub action_configuration_sha256: String,
    pub likelihood_model_sha256: String,
    pub cost_profile_sha256: String,
    pub support_start_sample: u64,
    pub support_end_sample: u64,
    pub sample_rate_hz: u32,
    pub channel_count: u16,
    pub outcome_id: String,
    /// Digest of the materialized analysis output, recomputed by the host.
    pub result_sha256: String,
    /// Digest of the upstream byte/support verification receipt.
    pub evidence_receipt_sha256: String,
    /// Measured cost, not the planner's forecast.
    pub actual_cost: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PosteriorEntryV1 {
    pub hypothesis_id: String,
    pub probability: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerminalDecisionV1 {
    pub decision_id: String,
    pub expected_loss: f64,
    pub interpretation: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionHistoryEntryV1 {
    pub receipt_id: String,
    pub step_index: u8,
    pub action_id: String,
    pub outcome_id: String,
    pub outcome_probability_mass: f64,
    pub actual_cost: f64,
    pub cumulative_actual_cost: f64,
    pub result_sha256: String,
    pub evidence_receipt_sha256: String,
    pub posterior_before: Vec<PosteriorEntryV1>,
    pub posterior_after: Vec<PosteriorEntryV1>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionStatusV1 {
    Active,
    Stopped,
    BudgetExceeded,
    LikelihoodContradiction,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionSessionV1 {
    pub schema_version: String,
    pub session_id: String,
    pub contract: ExecutionContractV1,
    pub posterior: Vec<PosteriorEntryV1>,
    pub remaining_budget: f64,
    pub steps_used: u8,
    pub used_action_ids: Vec<String>,
    pub consumed_receipt_ids: Vec<String>,
    pub history: Vec<ExecutionHistoryEntryV1>,
    pub status: ExecutionStatusV1,
    pub current_plan: Option<PlanReportV1>,
    pub terminal_decision: Option<TerminalDecisionV1>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuntimeError {
    InvalidSchema,
    InvalidIdentifier(&'static str),
    InvalidDigest(&'static str),
    InvalidSourceClock,
    InvalidActionBindings,
    InvalidSession,
    SessionNotActive,
    DuplicateReceipt,
    DuplicateAction,
    WrongSession,
    WrongStep,
    WrongTask,
    WrongSource,
    WrongAction,
    WrongImplementation,
    WrongConfiguration,
    WrongLikelihoodModel,
    WrongCostProfile,
    WrongSupport,
    UnknownOutcome,
    InvalidObservedCost,
    InvalidPosterior,
    Planner(String),
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::InvalidSchema => "unsupported execution schema",
            Self::InvalidIdentifier(field) => field,
            Self::InvalidDigest(field) => field,
            Self::InvalidSourceClock => "invalid source sample clock or support",
            Self::InvalidActionBindings => {
                "action bindings must cover every planner action exactly once"
            }
            Self::InvalidSession => "execution session invariants do not hold",
            Self::SessionNotActive => "session is not accepting observations",
            Self::DuplicateReceipt => "observation receipt has already been consumed",
            Self::DuplicateAction => "planner action has already been executed",
            Self::WrongSession => "receipt belongs to another session",
            Self::WrongStep => "receipt does not belong to the current plan epoch",
            Self::WrongTask => "receipt task does not match the planning task",
            Self::WrongSource => "receipt source digest does not match the session source",
            Self::WrongAction => "receipt action is not the action selected by the current plan",
            Self::WrongImplementation => "action implementation digest mismatch",
            Self::WrongConfiguration => "action configuration digest mismatch",
            Self::WrongLikelihoodModel => "likelihood model digest mismatch",
            Self::WrongCostProfile => "cost profile digest mismatch",
            Self::WrongSupport => "receipt support or sample clock mismatch",
            Self::UnknownOutcome => {
                "observed outcome is not in the selected action's outcome space"
            }
            Self::InvalidObservedCost => "actual action cost must be finite and strictly positive",
            Self::InvalidPosterior => "posterior must be finite, non-negative and normalized",
            Self::Planner(_) => "planner rejected the state derived from the actual observation",
        };
        match self {
            Self::Planner(detail) => write!(f, "{message}: {detail}"),
            _ => write!(f, "{message}"),
        }
    }
}

impl Error for RuntimeError {}

fn check_id(value: &str, field: &'static str) -> Result<(), RuntimeError> {
    if value.trim().is_empty() {
        Err(RuntimeError::InvalidIdentifier(field))
    } else {
        Ok(())
    }
}

fn check_digest(value: &str, field: &'static str) -> Result<(), RuntimeError> {
    if value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        Ok(())
    } else {
        Err(RuntimeError::InvalidDigest(field))
    }
}

fn action_binding<'a>(
    contract: &'a ExecutionContractV1,
    action_id: &str,
) -> Option<&'a ActionBindingV1> {
    contract
        .action_bindings
        .iter()
        .find(|binding| binding.action_id == action_id)
}

fn planner_action<'a>(problem: &'a ProblemV1, action_id: &str) -> Option<&'a ActionV1> {
    problem
        .actions
        .iter()
        .find(|action| action.action_id == action_id)
}

fn validate_contract(contract: &ExecutionContractV1) -> Result<(), RuntimeError> {
    if contract.schema_version != CONTRACT_SCHEMA {
        return Err(RuntimeError::InvalidSchema);
    }
    check_digest(&contract.source_audio_sha256, "source_audio_sha256")?;
    if contract.source_sample_count == 0
        || contract.sample_rate_hz == 0
        || contract.channel_count == 0
    {
        return Err(RuntimeError::InvalidSourceClock);
    }

    let mut binding_ids = BTreeSet::new();
    for binding in &contract.action_bindings {
        check_id(&binding.action_id, "action_id")?;
        check_digest(&binding.implementation_sha256, "implementation_sha256")?;
        check_digest(&binding.configuration_sha256, "configuration_sha256")?;
        if binding.support_start_sample >= binding.support_end_sample
            || binding.support_end_sample > contract.source_sample_count
            || !binding_ids.insert(binding.action_id.as_str())
        {
            return Err(RuntimeError::InvalidSourceClock);
        }
    }
    let action_ids: BTreeSet<_> = contract
        .problem
        .actions
        .iter()
        .map(|action| action.action_id.as_str())
        .collect();
    if action_ids.len() != contract.problem.actions.len()
        || binding_ids.len() != action_ids.len()
        || action_ids.iter().any(|id| !binding_ids.contains(id))
    {
        return Err(RuntimeError::InvalidActionBindings);
    }
    // The existing planner remains the authority for the likelihood table,
    // losses, action IDs, model digests and bounded search domain.
    plan(&contract.problem).map_err(|error| RuntimeError::Planner(error.to_string()))?;
    Ok(())
}

fn posterior_from_problem(problem: &ProblemV1) -> Vec<PosteriorEntryV1> {
    let mut posterior: Vec<_> = problem
        .hypotheses
        .iter()
        .map(|hypothesis| PosteriorEntryV1 {
            hypothesis_id: hypothesis.hypothesis_id.clone(),
            probability: hypothesis.prior,
        })
        .collect();
    posterior.sort_by(|left, right| left.hypothesis_id.cmp(&right.hypothesis_id));
    posterior
}

fn posterior_map(posterior: &[PosteriorEntryV1]) -> Result<BTreeMap<&str, f64>, RuntimeError> {
    let mut values = BTreeMap::new();
    for entry in posterior {
        check_id(&entry.hypothesis_id, "posterior.hypothesis_id")?;
        if !entry.probability.is_finite()
            || entry.probability < 0.0
            || values
                .insert(entry.hypothesis_id.as_str(), entry.probability)
                .is_some()
        {
            return Err(RuntimeError::InvalidPosterior);
        }
    }
    let total: f64 = values.values().sum();
    if values.is_empty() || !total.is_finite() || (total - 1.0).abs() > EPS {
        return Err(RuntimeError::InvalidPosterior);
    }
    Ok(values)
}

fn terminal_decision(
    problem: &ProblemV1,
    posterior: &[PosteriorEntryV1],
) -> Result<TerminalDecisionV1, RuntimeError> {
    let belief = posterior_map(posterior)?;
    let mut decisions = problem.decisions.clone();
    decisions.sort_by(|left, right| left.decision_id.cmp(&right.decision_id));
    let mut best: Option<TerminalDecisionV1> = None;
    for decision in decisions {
        let mut risk = 0.0;
        for hypothesis in &problem.hypotheses {
            let probability = *belief
                .get(hypothesis.hypothesis_id.as_str())
                .ok_or(RuntimeError::InvalidPosterior)?;
            let loss = problem
                .losses
                .iter()
                .find(|entry| {
                    entry.decision_id == decision.decision_id
                        && entry.hypothesis_id == hypothesis.hypothesis_id
                })
                .ok_or(RuntimeError::InvalidSession)?
                .loss;
            risk += probability * loss;
        }
        let candidate = TerminalDecisionV1 {
            decision_id: decision.decision_id,
            expected_loss: risk,
            interpretation:
                "Bayes-optimal under the supplied posterior and loss matrix; not ground-truth proof"
                    .to_owned(),
        };
        if best
            .as_ref()
            .is_none_or(|current| candidate.expected_loss < current.expected_loss - EPS)
        {
            best = Some(candidate);
        }
    }
    best.ok_or(RuntimeError::InvalidSession)
}

fn next_plan(
    contract: &ExecutionContractV1,
    posterior: &[PosteriorEntryV1],
    used_action_ids: &[String],
    remaining_budget: f64,
    steps_used: u8,
) -> Result<Option<PlanReportV1>, RuntimeError> {
    let remaining_steps = contract.problem.max_steps.saturating_sub(steps_used);
    if remaining_steps == 0 || remaining_budget <= EPS {
        return Ok(None);
    }
    let used: BTreeSet<&str> = used_action_ids.iter().map(String::as_str).collect();
    let mut problem = contract.problem.clone();
    let belief = posterior_map(posterior)?;
    for hypothesis in &mut problem.hypotheses {
        hypothesis.prior = *belief
            .get(hypothesis.hypothesis_id.as_str())
            .ok_or(RuntimeError::InvalidPosterior)?;
    }
    problem
        .actions
        .retain(|action| !used.contains(action.action_id.as_str()));
    if problem.actions.is_empty() {
        return Ok(None);
    }
    problem.resource_budget = remaining_budget;
    problem.max_steps = remaining_steps;
    plan(&problem)
        .map(Some)
        .map_err(|error| RuntimeError::Planner(error.to_string()))
}

fn plan_action(plan_report: &PlanReportV1) -> Option<&str> {
    match &plan_report.plan {
        PlanNodeV1::Measure { action_id, .. } => Some(action_id.as_str()),
        PlanNodeV1::Stop { .. } => None,
    }
}

fn status_for_plan(plan_report: Option<&PlanReportV1>) -> ExecutionStatusV1 {
    match plan_report {
        Some(report) if plan_action(report).is_some() => ExecutionStatusV1::Active,
        _ => ExecutionStatusV1::Stopped,
    }
}

fn validate_session(session: &ExecutionSessionV1) -> Result<(), RuntimeError> {
    if session.schema_version != SESSION_SCHEMA {
        return Err(RuntimeError::InvalidSchema);
    }
    check_id(&session.session_id, "session_id")?;
    validate_contract(&session.contract)?;

    if !session.remaining_budget.is_finite()
        || session.remaining_budget < 0.0
        || session.steps_used > session.contract.problem.max_steps
        || session.history.len() != session.steps_used as usize
        || session.used_action_ids.len() != session.steps_used as usize
        || session.consumed_receipt_ids.len() != session.steps_used as usize
    {
        return Err(RuntimeError::InvalidSession);
    }

    let mut used_actions = BTreeSet::new();
    let mut used_receipts = BTreeSet::new();
    let mut cumulative_cost = 0.0;
    for (index, entry) in session.history.iter().enumerate() {
        if entry.step_index as usize != index
            || !used_actions.insert(entry.action_id.as_str())
            || !used_receipts.insert(entry.receipt_id.as_str())
            || !session.used_action_ids.contains(&entry.action_id)
            || !session.consumed_receipt_ids.contains(&entry.receipt_id)
            || !entry.actual_cost.is_finite()
            || entry.actual_cost <= 0.0
            || !entry.outcome_probability_mass.is_finite()
            || !(0.0..=1.0 + EPS).contains(&entry.outcome_probability_mass)
        {
            return Err(RuntimeError::InvalidSession);
        }
        check_digest(&entry.result_sha256, "history.result_sha256")?;
        check_digest(
            &entry.evidence_receipt_sha256,
            "history.evidence_receipt_sha256",
        )?;
        posterior_map(&entry.posterior_before)?;
        posterior_map(&entry.posterior_after)?;
        cumulative_cost += entry.actual_cost;
        if (entry.cumulative_actual_cost - cumulative_cost).abs() > EPS {
            return Err(RuntimeError::InvalidSession);
        }
        if index > 0 && session.history[index - 1].posterior_after != entry.posterior_before {
            return Err(RuntimeError::InvalidSession);
        }
    }
    if used_actions.len() != session.used_action_ids.len()
        || used_receipts.len() != session.consumed_receipt_ids.len()
        || (session.remaining_budget
            - (session.contract.problem.resource_budget - cumulative_cost).max(0.0))
        .abs()
            > EPS
    {
        return Err(RuntimeError::InvalidSession);
    }
    let expected_initial_ids: BTreeSet<_> = session
        .contract
        .problem
        .hypotheses
        .iter()
        .map(|hypothesis| hypothesis.hypothesis_id.as_str())
        .collect();
    let posterior_ids: BTreeSet<_> = session
        .posterior
        .iter()
        .map(|entry| entry.hypothesis_id.as_str())
        .collect();
    if expected_initial_ids != posterior_ids {
        return Err(RuntimeError::InvalidPosterior);
    }
    posterior_map(&session.posterior)?;
    if let Some(last) = session.history.last() {
        if last.posterior_after != session.posterior {
            return Err(RuntimeError::InvalidSession);
        }
    } else if session.posterior != posterior_from_problem(&session.contract.problem) {
        return Err(RuntimeError::InvalidSession);
    }

    let expected_plan = if matches!(
        session.status,
        ExecutionStatusV1::BudgetExceeded | ExecutionStatusV1::LikelihoodContradiction
    ) {
        None
    } else {
        next_plan(
            &session.contract,
            &session.posterior,
            &session.used_action_ids,
            session.remaining_budget,
            session.steps_used,
        )?
    };
    if expected_plan != session.current_plan {
        return Err(RuntimeError::InvalidSession);
    }
    match session.status {
        ExecutionStatusV1::Active => {
            if session
                .current_plan
                .as_ref()
                .and_then(plan_action)
                .is_none()
                || session.terminal_decision.is_some()
                || cumulative_cost > session.contract.problem.resource_budget + EPS
            {
                return Err(RuntimeError::InvalidSession);
            }
        }
        ExecutionStatusV1::Stopped => {
            if session
                .current_plan
                .as_ref()
                .and_then(plan_action)
                .is_some()
                || cumulative_cost > session.contract.problem.resource_budget + EPS
            {
                return Err(RuntimeError::InvalidSession);
            }
        }
        ExecutionStatusV1::BudgetExceeded => {
            if session.current_plan.is_some()
                || cumulative_cost <= session.contract.problem.resource_budget + EPS
            {
                return Err(RuntimeError::InvalidSession);
            }
        }
        ExecutionStatusV1::LikelihoodContradiction => {
            if session.current_plan.is_some()
                || session
                    .history
                    .last()
                    .is_none_or(|entry| entry.outcome_probability_mass > 0.0)
            {
                return Err(RuntimeError::InvalidSession);
            }
        }
    }
    let expected_terminal = match session.status {
        ExecutionStatusV1::Stopped | ExecutionStatusV1::BudgetExceeded => Some(terminal_decision(
            &session.contract.problem,
            &session.posterior,
        )?),
        ExecutionStatusV1::Active | ExecutionStatusV1::LikelihoodContradiction => None,
    };
    if session.terminal_decision != expected_terminal {
        return Err(RuntimeError::InvalidSession);
    }
    Ok(())
}

/// Start a session from a validated immutable planning contract. The source
/// digest and sample clock are supplied by the host after exact-byte inspection.
pub fn start_execution(
    contract: ExecutionContractV1,
    session_id: impl Into<String>,
) -> Result<ExecutionSessionV1, RuntimeError> {
    validate_contract(&contract)?;
    let session_id = session_id.into();
    check_id(&session_id, "session_id")?;
    let posterior = posterior_from_problem(&contract.problem);
    let remaining_budget = contract.problem.resource_budget;
    let current_plan = next_plan(&contract, &posterior, &[], remaining_budget, 0)?;
    let status = status_for_plan(current_plan.as_ref());
    let terminal_decision = if status == ExecutionStatusV1::Stopped {
        Some(terminal_decision(&contract.problem, &posterior)?)
    } else {
        None
    };
    let session = ExecutionSessionV1 {
        schema_version: SESSION_SCHEMA.to_owned(),
        session_id,
        contract,
        posterior,
        remaining_budget,
        steps_used: 0,
        used_action_ids: Vec::new(),
        consumed_receipt_ids: Vec::new(),
        history: Vec::new(),
        status,
        current_plan,
        terminal_decision,
    };
    validate_session(&session)?;
    Ok(session)
}

/// Apply one real observation exactly once, then replan from the resulting
/// posterior and measured cost. A model-impossible observation is retained as
/// a terminal contradiction; it is never silently renormalized or discarded.
/// An actual budget overrun is also retained and terminates further execution.
pub fn apply_observation(
    mut session: ExecutionSessionV1,
    receipt: ObservationReceiptV1,
) -> Result<ExecutionSessionV1, RuntimeError> {
    validate_session(&session)?;
    if session.status != ExecutionStatusV1::Active {
        return Err(RuntimeError::SessionNotActive);
    }
    check_id(&receipt.receipt_id, "receipt_id")?;
    check_id(&receipt.outcome_id, "outcome_id")?;
    if session
        .consumed_receipt_ids
        .iter()
        .any(|id| id == &receipt.receipt_id)
    {
        return Err(RuntimeError::DuplicateReceipt);
    }
    if receipt.session_id != session.session_id {
        return Err(RuntimeError::WrongSession);
    }
    if receipt.step_index != session.steps_used {
        return Err(RuntimeError::WrongStep);
    }
    if receipt.task_id != session.contract.problem.task_id {
        return Err(RuntimeError::WrongTask);
    }
    if receipt.source_audio_sha256 != session.contract.source_audio_sha256 {
        return Err(RuntimeError::WrongSource);
    }
    if !receipt.actual_cost.is_finite() || receipt.actual_cost <= 0.0 {
        return Err(RuntimeError::InvalidObservedCost);
    }
    check_digest(&receipt.result_sha256, "result_sha256")?;
    check_digest(&receipt.evidence_receipt_sha256, "evidence_receipt_sha256")?;

    let expected_action_id = session
        .current_plan
        .as_ref()
        .and_then(plan_action)
        .ok_or(RuntimeError::SessionNotActive)?;
    if receipt.action_id != expected_action_id {
        return Err(RuntimeError::WrongAction);
    }
    if session
        .used_action_ids
        .iter()
        .any(|id| id == expected_action_id)
    {
        return Err(RuntimeError::DuplicateAction);
    }
    let action = planner_action(&session.contract.problem, expected_action_id)
        .ok_or(RuntimeError::WrongAction)?;
    let binding = action_binding(&session.contract, expected_action_id)
        .ok_or(RuntimeError::InvalidActionBindings)?;
    if receipt.action_implementation_sha256 != binding.implementation_sha256 {
        return Err(RuntimeError::WrongImplementation);
    }
    if receipt.action_configuration_sha256 != binding.configuration_sha256 {
        return Err(RuntimeError::WrongConfiguration);
    }
    if receipt.likelihood_model_sha256 != action.likelihood_model_sha256 {
        return Err(RuntimeError::WrongLikelihoodModel);
    }
    if receipt.cost_profile_sha256 != session.contract.problem.cost_profile_sha256 {
        return Err(RuntimeError::WrongCostProfile);
    }
    if receipt.support_start_sample != binding.support_start_sample
        || receipt.support_end_sample != binding.support_end_sample
        || receipt.sample_rate_hz != session.contract.sample_rate_hz
        || receipt.channel_count != session.contract.channel_count
        || receipt.support_start_sample >= receipt.support_end_sample
        || receipt.support_end_sample > session.contract.source_sample_count
    {
        return Err(RuntimeError::WrongSupport);
    }
    let outcome = action
        .outcomes
        .iter()
        .find(|outcome| outcome.outcome_id == receipt.outcome_id)
        .ok_or(RuntimeError::UnknownOutcome)?;

    let mut likelihood_by_hypothesis = BTreeMap::new();
    for likelihood in &outcome.likelihoods {
        likelihood_by_hypothesis.insert(likelihood.hypothesis_id.as_str(), likelihood.probability);
    }
    let unnormalized: Vec<(String, f64)> = session
        .posterior
        .iter()
        .map(|entry| {
            let likelihood = likelihood_by_hypothesis
                .get(entry.hypothesis_id.as_str())
                .copied()
                .unwrap_or(0.0);
            (entry.hypothesis_id.clone(), entry.probability * likelihood)
        })
        .collect();
    let outcome_mass: f64 = unnormalized.iter().map(|(_, value)| value).sum();
    let posterior_before = session.posterior.clone();
    let cumulative_actual_cost = session
        .history
        .last()
        .map(|entry| entry.cumulative_actual_cost)
        .unwrap_or(0.0)
        + receipt.actual_cost;

    session.used_action_ids.push(receipt.action_id.clone());
    session
        .consumed_receipt_ids
        .push(receipt.receipt_id.clone());
    session.steps_used = session.steps_used.saturating_add(1);

    if !outcome_mass.is_finite() || outcome_mass <= 0.0 {
        session.history.push(ExecutionHistoryEntryV1 {
            receipt_id: receipt.receipt_id,
            step_index: receipt.step_index,
            action_id: receipt.action_id,
            outcome_id: receipt.outcome_id,
            outcome_probability_mass: 0.0,
            actual_cost: receipt.actual_cost,
            cumulative_actual_cost,
            result_sha256: receipt.result_sha256,
            evidence_receipt_sha256: receipt.evidence_receipt_sha256,
            posterior_before: posterior_before.clone(),
            posterior_after: posterior_before,
        });
        session.remaining_budget = (session.remaining_budget - receipt.actual_cost).max(0.0);
        session.status = ExecutionStatusV1::LikelihoodContradiction;
        session.current_plan = None;
        session.terminal_decision = None;
        validate_session(&session)?;
        return Ok(session);
    }

    let mut posterior_after: Vec<PosteriorEntryV1> = unnormalized
        .into_iter()
        .map(|(hypothesis_id, probability)| PosteriorEntryV1 {
            hypothesis_id,
            probability: probability / outcome_mass,
        })
        .collect();
    // Canonical hypothesis order is stable across receipt and input order.
    posterior_after.sort_by(|left, right| left.hypothesis_id.cmp(&right.hypothesis_id));
    session.posterior = posterior_after.clone();
    session.remaining_budget = (session.remaining_budget - receipt.actual_cost).max(0.0);
    session.history.push(ExecutionHistoryEntryV1 {
        receipt_id: receipt.receipt_id,
        step_index: receipt.step_index,
        action_id: receipt.action_id,
        outcome_id: receipt.outcome_id,
        outcome_probability_mass: outcome_mass,
        actual_cost: receipt.actual_cost,
        cumulative_actual_cost,
        result_sha256: receipt.result_sha256,
        evidence_receipt_sha256: receipt.evidence_receipt_sha256,
        posterior_before,
        posterior_after,
    });

    if cumulative_actual_cost > session.contract.problem.resource_budget + EPS {
        session.status = ExecutionStatusV1::BudgetExceeded;
        session.current_plan = None;
        session.terminal_decision = Some(terminal_decision(
            &session.contract.problem,
            &session.posterior,
        )?);
    } else {
        session.current_plan = next_plan(
            &session.contract,
            &session.posterior,
            &session.used_action_ids,
            session.remaining_budget,
            session.steps_used,
        )?;
        session.status = status_for_plan(session.current_plan.as_ref());
        session.terminal_decision = if session.status == ExecutionStatusV1::Stopped {
            Some(terminal_decision(
                &session.contract.problem,
                &session.posterior,
            )?)
        } else {
            None
        };
    }
    validate_session(&session)?;
    Ok(session)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Debug, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct ReplayFixtureV1 {
        schema_version: String,
        session_id: String,
        contract: ExecutionContractV1,
        receipts: Vec<ObservationReceiptV1>,
        expected_status: ExecutionStatusV1,
        expected_posterior: Vec<PosteriorEntryV1>,
        expected_decision_id: String,
    }

    fn fixture() -> ReplayFixtureV1 {
        serde_json::from_str(include_str!(
            "../../../benchmarks/mel/fixtures/mel-hear-018-runtime-xor-v0-1.json"
        ))
        .expect("runtime fixture must parse")
    }

    #[test]
    fn xor_runtime_replays_actual_receipts_and_replans() {
        let fixture = fixture();
        assert_eq!(fixture.schema_version, "mel-hear-018-runtime-replay-v0.1");
        let mut session =
            start_execution(fixture.contract, fixture.session_id).expect("start execution");
        assert_eq!(session.status, ExecutionStatusV1::Active);
        assert_eq!(
            session.current_plan.as_ref().and_then(plan_action),
            Some("probe_A_bit1")
        );

        for receipt in fixture.receipts {
            session = apply_observation(session, receipt).expect("apply actual observation");
        }
        assert_eq!(session.status, fixture.expected_status);
        assert_eq!(session.posterior, fixture.expected_posterior);
        assert_eq!(session.steps_used, 2);
        assert_eq!(
            session.terminal_decision.as_ref().unwrap().decision_id,
            fixture.expected_decision_id
        );
        assert_eq!(
            session.terminal_decision.as_ref().unwrap().expected_loss,
            0.0
        );
        assert_eq!(session.remaining_budget, 0.0);
    }

    fn active_session() -> ExecutionSessionV1 {
        let fixture = fixture();
        start_execution(fixture.contract, fixture.session_id).expect("start execution")
    }

    fn first_receipt() -> ObservationReceiptV1 {
        fixture().receipts[0].clone()
    }

    #[test]
    fn rejects_wrong_source_before_belief_update() {
        let session = active_session();
        let mut receipt = first_receipt();
        receipt.source_audio_sha256 =
            "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee".to_owned();
        assert_eq!(
            apply_observation(session, receipt).unwrap_err(),
            RuntimeError::WrongSource
        );
    }

    #[test]
    fn rejects_wrong_plan_epoch() {
        let session = active_session();
        let mut receipt = first_receipt();
        receipt.step_index = 1;
        assert_eq!(
            apply_observation(session, receipt).unwrap_err(),
            RuntimeError::WrongStep
        );
    }

    #[test]
    fn rejects_action_not_selected_by_current_plan() {
        let session = active_session();
        let mut receipt = first_receipt();
        receipt.action_id = "probe_B_bit2".to_owned();
        assert_eq!(
            apply_observation(session, receipt).unwrap_err(),
            RuntimeError::WrongAction
        );
    }

    #[test]
    fn rejects_wrong_action_configuration() {
        let session = active_session();
        let mut receipt = first_receipt();
        receipt.action_configuration_sha256 =
            "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff".to_owned();
        assert_eq!(
            apply_observation(session, receipt).unwrap_err(),
            RuntimeError::WrongConfiguration
        );
    }

    #[test]
    fn rejects_wrong_support_even_when_source_matches() {
        let session = active_session();
        let mut receipt = first_receipt();
        receipt.support_end_sample -= 1;
        assert_eq!(
            apply_observation(session, receipt).unwrap_err(),
            RuntimeError::WrongSupport
        );
    }

    #[test]
    fn rejects_unmodelled_outcome() {
        let session = active_session();
        let mut receipt = first_receipt();
        receipt.outcome_id = "invented_outcome".to_owned();
        assert_eq!(
            apply_observation(session, receipt).unwrap_err(),
            RuntimeError::UnknownOutcome
        );
    }

    #[test]
    fn duplicate_receipt_is_rejected_after_a_valid_transition() {
        let mut session = active_session();
        let receipt = first_receipt();
        session = apply_observation(session, receipt.clone()).expect("first use");
        assert_eq!(
            apply_observation(session, receipt).unwrap_err(),
            RuntimeError::DuplicateReceipt
        );
    }

    #[test]
    fn impossible_observation_is_recorded_and_stops_without_renormalizing() {
        let mut fixture = fixture();
        for hypothesis in &mut fixture.contract.problem.hypotheses {
            hypothesis.prior = match hypothesis.hypothesis_id.as_str() {
                "h00" | "h01" => 0.5,
                _ => 0.0,
            };
        }
        let action = fixture
            .contract
            .problem
            .actions
            .iter_mut()
            .find(|action| action.action_id == "probe_B_bit2")
            .expect("second probe");
        for outcome in &mut action.outcomes {
            for likelihood in &mut outcome.likelihoods {
                if likelihood.hypothesis_id == "h10" || likelihood.hypothesis_id == "h11" {
                    likelihood.probability = 0.0;
                }
            }
        }
        action.outcomes.push(crate::OutcomeV1 {
            outcome_id: "outside_current_support".to_owned(),
            likelihoods: vec![
                crate::LikelihoodV1 {
                    hypothesis_id: "h00".to_owned(),
                    probability: 0.0,
                },
                crate::LikelihoodV1 {
                    hypothesis_id: "h01".to_owned(),
                    probability: 0.0,
                },
                crate::LikelihoodV1 {
                    hypothesis_id: "h10".to_owned(),
                    probability: 1.0,
                },
                crate::LikelihoodV1 {
                    hypothesis_id: "h11".to_owned(),
                    probability: 1.0,
                },
            ],
        });
        let mut session =
            start_execution(fixture.contract, fixture.session_id).expect("start narrowed session");
        assert_eq!(
            session.current_plan.as_ref().and_then(plan_action),
            Some("probe_B_bit2")
        );
        let mut receipt = fixture.receipts[1].clone();
        receipt.step_index = 0;
        receipt.action_id = "probe_B_bit2".to_owned();
        receipt.outcome_id = "outside_current_support".to_owned();
        receipt.actual_cost = 1.0;
        let result = apply_observation(session, receipt).expect("retain contradictory observation");
        assert_eq!(result.status, ExecutionStatusV1::LikelihoodContradiction);
        assert_eq!(result.posterior[0].probability, 0.5);
        assert_eq!(result.posterior[1].probability, 0.5);
        assert_eq!(result.history.len(), 1);
        assert_eq!(result.history[0].outcome_probability_mass, 0.0);
    }

    #[test]
    fn actual_cost_overrun_is_recorded_and_terminates() {
        let session = active_session();
        let mut receipt = first_receipt();
        receipt.actual_cost = 3.0;
        let result = apply_observation(session, receipt).expect("record real overrun");
        assert_eq!(result.status, ExecutionStatusV1::BudgetExceeded);
        assert_eq!(result.remaining_budget, 0.0);
        assert_eq!(result.history.len(), 1);
        assert_eq!(result.history[0].actual_cost, 3.0);
    }

    #[test]
    fn tampered_current_plan_is_rejected() {
        let mut session = active_session();
        session.current_plan.as_mut().unwrap().task_id = "other-task".to_owned();
        assert_eq!(
            apply_observation(session, first_receipt()).unwrap_err(),
            RuntimeError::InvalidSession
        );
    }

    #[test]
    fn outcome_receipt_requires_exact_action_model_and_cost_profile() {
        let session = active_session();
        let mut receipt = first_receipt();
        receipt.likelihood_model_sha256 =
            "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff".to_owned();
        assert_eq!(
            apply_observation(session, receipt).unwrap_err(),
            RuntimeError::WrongLikelihoodModel
        );

        let session = active_session();
        let mut receipt = first_receipt();
        receipt.cost_profile_sha256 =
            "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff".to_owned();
        assert_eq!(
            apply_observation(session, receipt).unwrap_err(),
            RuntimeError::WrongCostProfile
        );
    }
}
