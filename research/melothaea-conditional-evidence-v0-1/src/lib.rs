#![forbid(unsafe_code)]

//! Dependence-aware likelihood replay for sequential auditory measurements.
//!
//! This crate is not a planner and not an audio decoder. It consumes explicit
//! conditional likelihood tables and actual-observation references from the
//! receipt-bound execution layer. It never multiplies marginal action
//! likelihoods by default. Every step requires a model row for the exact
//! preceding observation history.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

const PROBLEM_SCHEMA: &str = "mel-hear-024-conditional-evidence-problem-v0.1";
const REPLAY_SCHEMA: &str = "mel-hear-024-conditional-evidence-replay-v0.1";
const REPORT_SCHEMA: &str = "mel-hear-024-conditional-evidence-report-v0.1";
const MAX_HYPOTHESES: usize = 8;
const MAX_ACTIONS: usize = 4;
const MAX_HISTORY: usize = 3;
const MAX_OUTCOMES: usize = 4;
const EPS: f64 = 1.0e-12;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConditionalEvidenceProblemV1 {
    pub schema_version: String,
    pub task_id: String,
    pub source_audio_sha256: String,
    pub hypotheses: Vec<HypothesisV1>,
    pub actions: Vec<ConditionalActionV1>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HypothesisV1 {
    pub hypothesis_id: String,
    pub prior: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConditionalActionV1 {
    pub action_id: String,
    pub implementation_sha256: String,
    pub configuration_sha256: String,
    pub evidence_ancestor_sha256: Vec<String>,
    pub evidence_lineage_sha256: String,
    pub conditional_model_sha256: String,
    pub histories: Vec<HistoryConditionalV1>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObservedEvidenceV1 {
    pub action_id: String,
    pub outcome_id: String,
    pub result_sha256: String,
    /// Digest of an upstream observation receipt already validated by its
    /// owning execution/receipt authority.
    pub observation_receipt_sha256: String,
    pub action_implementation_sha256: String,
    pub action_configuration_sha256: String,
    pub evidence_lineage_sha256: String,
    pub conditional_model_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HistoryConditionalV1 {
    /// Ordered actual-observation references conditioning this likelihood row.
    pub history: Vec<ObservedEvidenceV1>,
    pub history_sha256: String,
    pub outcomes: Vec<OutcomeLikelihoodV1>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutcomeLikelihoodV1 {
    pub outcome_id: String,
    pub likelihoods: Vec<HypothesisLikelihoodV1>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HypothesisLikelihoodV1 {
    pub hypothesis_id: String,
    pub probability: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayRequestV1 {
    pub schema_version: String,
    pub replay_id: String,
    pub problem: ConditionalEvidenceProblemV1,
    pub observations: Vec<ObservedEvidenceV1>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplayStatusV1 {
    Completed,
    LikelihoodContradiction,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BeliefEntryV1 {
    pub hypothesis_id: String,
    pub probability: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConditionalStepReportV1 {
    pub step_index: u8,
    pub action_id: String,
    pub outcome_id: String,
    pub history_sha256: String,
    pub conditional_model_sha256: String,
    pub evidence_lineage_sha256: String,
    pub shared_ancestor_sha256: Vec<String>,
    pub predictive_probability: f64,
    pub posterior_before: Vec<BeliefEntryV1>,
    pub posterior_after: Vec<BeliefEntryV1>,
    /// H(posterior_before) - H(posterior_after), in bits. This is a realized
    /// posterior change, not the ex-ante expected value of information.
    pub realized_entropy_reduction_bits: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConditionalReplayReportV1 {
    pub schema_version: String,
    pub replay_id: String,
    pub task_id: String,
    pub source_audio_sha256: String,
    pub status: ReplayStatusV1,
    pub steps: Vec<ConditionalStepReportV1>,
    pub final_posterior: Vec<BeliefEntryV1>,
    pub final_history_sha256: String,
    pub claim_boundary: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayEnvelopeV1 {
    pub report: ConditionalReplayReportV1,
    pub report_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvidenceError {
    InvalidSchema,
    InvalidIdentifier(&'static str),
    InvalidDigest(&'static str),
    InvalidPrior,
    InvalidProbability,
    InvalidLikelihoodNormalization,
    InvalidModelDigest(&'static str),
    InvalidLineage(&'static str),
    DuplicateIdentifier(&'static str),
    DuplicateHistory,
    DuplicateOutcome,
    IncompleteLikelihoodTable,
    ResourceLimit,
    UnknownAction,
    UnknownOutcome,
    UnmodeledHistory,
    HistoryDigestMismatch,
    WrongSource,
    WrongImplementation,
    WrongConfiguration,
    WrongLineage,
    WrongConditionalModel,
    RepeatedAction,
    DuplicateReceipt,
    LikelihoodContradiction,
    ArithmeticOverflow,
    JsonSerialization,
}

impl fmt::Display for EvidenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSchema => write!(f, "unsupported dependence-aware evidence schema"),
            Self::InvalidIdentifier(field) => write!(f, "{field} must not be empty"),
            Self::InvalidDigest(field) => write!(f, "{field} must be lowercase SHA-256"),
            Self::InvalidPrior => write!(f, "hypothesis priors must be finite, non-negative and sum to one"),
            Self::InvalidProbability => write!(f, "likelihood probabilities must be finite and within [0, 1]"),
            Self::InvalidLikelihoodNormalization => write!(f, "conditional outcome likelihoods must normalize per hypothesis"),
            Self::InvalidModelDigest(field) => write!(f, "{field} does not match canonical model bytes"),
            Self::InvalidLineage(field) => write!(f, "{field} is incomplete, duplicated or not canonically ordered"),
            Self::DuplicateIdentifier(field) => write!(f, "duplicate {field}"),
            Self::DuplicateHistory => write!(f, "duplicate conditional history key"),
            Self::DuplicateOutcome => write!(f, "duplicate outcome ID"),
            Self::IncompleteLikelihoodTable => write!(f, "conditional likelihood row must contain every hypothesis exactly once"),
            Self::ResourceLimit => write!(f, "problem exceeds the bounded v0.1 domain"),
            Self::UnknownAction => write!(f, "observation action is not in the registered action catalogue"),
            Self::UnknownOutcome => write!(f, "observation outcome is not in the selected conditional model"),
            Self::UnmodeledHistory => write!(f, "no conditional likelihood model exists for this exact history; independence fallback is forbidden"),
            Self::HistoryDigestMismatch => write!(f, "history digest does not match exact ordered observation references"),
            Self::WrongSource => write!(f, "action lineage does not bind the problem's exact source audio"),
            Self::WrongImplementation => write!(f, "observation implementation digest differs from registered action"),
            Self::WrongConfiguration => write!(f, "observation configuration digest differs from registered action"),
            Self::WrongLineage => write!(f, "observation evidence-lineage digest differs from registered action"),
            Self::WrongConditionalModel => write!(f, "observation conditional-model digest differs from registered action"),
            Self::RepeatedAction => write!(f, "v0.1 action catalogue permits one use per action ID"),
            Self::DuplicateReceipt => write!(f, "observation receipt has already appeared in the replay history"),
            Self::LikelihoodContradiction => write!(f, "observed outcome has zero predictive probability under the conditional model"),
            Self::ArithmeticOverflow => write!(f, "posterior or entropy arithmetic overflowed"),
            Self::JsonSerialization => write!(f, "canonical report serialization failed"),
        }
    }
}

impl Error for EvidenceError {}

fn check_id(value: &str, field: &'static str) -> Result<(), EvidenceError> {
    if value.trim().is_empty() {
        Err(EvidenceError::InvalidIdentifier(field))
    } else {
        Ok(())
    }
}

fn check_digest(value: &str, field: &'static str) -> Result<(), EvidenceError> {
    if value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        Ok(())
    } else {
        Err(EvidenceError::InvalidDigest(field))
    }
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn history_digest(history: &[ObservedEvidenceV1]) -> Result<String, EvidenceError> {
    let bytes = serde_json::to_vec(history).map_err(|_| EvidenceError::JsonSerialization)?;
    Ok(sha256(&bytes))
}

fn lineage_digest(ancestors: &[String]) -> Result<String, EvidenceError> {
    let bytes = serde_json::to_vec(ancestors).map_err(|_| EvidenceError::JsonSerialization)?;
    Ok(sha256(&bytes))
}

fn model_digest(histories: &[HistoryConditionalV1]) -> Result<String, EvidenceError> {
    let bytes = serde_json::to_vec(histories).map_err(|_| EvidenceError::JsonSerialization)?;
    Ok(sha256(&bytes))
}

fn validate_observed_ref(value: &ObservedEvidenceV1) -> Result<(), EvidenceError> {
    check_id(&value.action_id, "history.action_id")?;
    check_id(&value.outcome_id, "history.outcome_id")?;
    check_digest(&value.result_sha256, "history.result_sha256")?;
    check_digest(
        &value.observation_receipt_sha256,
        "history.observation_receipt_sha256",
    )?;
    check_digest(
        &value.action_implementation_sha256,
        "history.action_implementation_sha256",
    )?;
    check_digest(
        &value.action_configuration_sha256,
        "history.action_configuration_sha256",
    )?;
    check_digest(
        &value.evidence_lineage_sha256,
        "history.evidence_lineage_sha256",
    )?;
    check_digest(
        &value.conditional_model_sha256,
        "history.conditional_model_sha256",
    )?;
    Ok(())
}

fn action<'a>(
    problem: &'a ConditionalEvidenceProblemV1,
    action_id: &str,
) -> Option<&'a ConditionalActionV1> {
    problem.actions.iter().find(|item| item.action_id == action_id)
}

fn find_history_model<'a>(
    action: &'a ConditionalActionV1,
    history: &[ObservedEvidenceV1],
) -> Option<&'a HistoryConditionalV1> {
    action.histories.iter().find(|item| item.history == history)
}

fn validate_problem(problem: &ConditionalEvidenceProblemV1) -> Result<(), EvidenceError> {
    if problem.schema_version != PROBLEM_SCHEMA {
        return Err(EvidenceError::InvalidSchema);
    }
    check_id(&problem.task_id, "task_id")?;
    check_digest(&problem.source_audio_sha256, "source_audio_sha256")?;
    if problem.hypotheses.len() < 2
        || problem.hypotheses.len() > MAX_HYPOTHESES
        || problem.actions.is_empty()
        || problem.actions.len() > MAX_ACTIONS
    {
        return Err(EvidenceError::ResourceLimit);
    }

    let mut hypothesis_ids = BTreeSet::new();
    let mut actions = BTreeSet::new();
    let mut prior_total = 0.0;
    for hypothesis in &problem.hypotheses {
        check_id(&hypothesis.hypothesis_id, "hypothesis_id")?;
        if !hypothesis_ids.insert(hypothesis.hypothesis_id.as_str()) {
            return Err(EvidenceError::DuplicateIdentifier("hypothesis_id"));
        }
        if !hypothesis.prior.is_finite() || hypothesis.prior < 0.0 {
            return Err(EvidenceError::InvalidPrior);
        }
        prior_total += hypothesis.prior;
    }
    if !prior_total.is_finite() || (prior_total - 1.0).abs() > EPS {
        return Err(EvidenceError::InvalidPrior);
    }

    for action_model in &problem.actions {
        check_id(&action_model.action_id, "action_id")?;
        check_digest(&action_model.implementation_sha256, "implementation_sha256")?;
        check_digest(&action_model.configuration_sha256, "configuration_sha256")?;
        check_digest(&action_model.evidence_lineage_sha256, "evidence_lineage_sha256")?;
        check_digest(&action_model.conditional_model_sha256, "conditional_model_sha256")?;
        if !actions.insert(action_model.action_id.as_str()) {
            return Err(EvidenceError::DuplicateIdentifier("action_id"));
        }
        if action_model.histories.is_empty() || action_model.histories.len() > 32 {
            return Err(EvidenceError::ResourceLimit);
        }
        if action_model.evidence_ancestor_sha256.is_empty()
            || !action_model.evidence_ancestor_sha256.contains(&problem.source_audio_sha256)
            || action_model.evidence_ancestor_sha256.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(EvidenceError::InvalidLineage("evidence_ancestor_sha256"));
        }
        let mut ancestor_set = BTreeSet::new();
        for ancestor in &action_model.evidence_ancestor_sha256 {
            check_digest(ancestor, "evidence_ancestor_sha256")?;
            if !ancestor_set.insert(ancestor.as_str()) {
                return Err(EvidenceError::InvalidLineage("duplicate evidence ancestor"));
            }
        }
        if lineage_digest(&action_model.evidence_ancestor_sha256)?
            != action_model.evidence_lineage_sha256
        {
            return Err(EvidenceError::InvalidLineage("evidence_lineage_sha256"));
        }
        if model_digest(&action_model.histories)? != action_model.conditional_model_sha256 {
            return Err(EvidenceError::InvalidModelDigest("conditional_model_sha256"));
        }

        let mut history_keys = BTreeSet::new();
        for conditional in &action_model.histories {
            if conditional.history.len() > MAX_HISTORY || conditional.outcomes.is_empty()
                || conditional.outcomes.len() > MAX_OUTCOMES
            {
                return Err(EvidenceError::ResourceLimit);
            }
            if history_digest(&conditional.history)? != conditional.history_sha256 {
                return Err(EvidenceError::HistoryDigestMismatch);
            }
            if !history_keys.insert(conditional.history_sha256.as_str()) {
                return Err(EvidenceError::DuplicateHistory);
            }

            let mut prior_action_ids = BTreeSet::new();
            for (index, history_item) in conditional.history.iter().enumerate() {
                validate_observed_ref(history_item)?;
                if !prior_action_ids.insert(history_item.action_id.as_str()) {
                    return Err(EvidenceError::RepeatedAction);
                }
                let previous_action = action(problem, &history_item.action_id)
                    .ok_or(EvidenceError::UnknownAction)?;
                if history_item.action_implementation_sha256 != previous_action.implementation_sha256 {
                    return Err(EvidenceError::WrongImplementation);
                }
                if history_item.action_configuration_sha256 != previous_action.configuration_sha256 {
                    return Err(EvidenceError::WrongConfiguration);
                }
                if history_item.evidence_lineage_sha256 != previous_action.evidence_lineage_sha256 {
                    return Err(EvidenceError::WrongLineage);
                }
                if history_item.conditional_model_sha256 != previous_action.conditional_model_sha256 {
                    return Err(EvidenceError::WrongConditionalModel);
                }
                let prefix = &conditional.history[..index];
                let prior_model = find_history_model(previous_action, prefix)
                    .ok_or(EvidenceError::UnmodeledHistory)?;
                if !prior_model.outcomes.iter().any(|outcome| outcome.outcome_id == history_item.outcome_id) {
                    return Err(EvidenceError::UnknownOutcome);
                }
            }

            let mut outcome_ids = BTreeSet::new();
            let mut normalized = vec![0.0; problem.hypotheses.len()];
            for outcome in &conditional.outcomes {
                check_id(&outcome.outcome_id, "outcome_id")?;
                if !outcome_ids.insert(outcome.outcome_id.as_str()) {
                    return Err(EvidenceError::DuplicateOutcome);
                }
                let mut likelihoods = BTreeMap::new();
                for likelihood in &outcome.likelihoods {
                    check_id(&likelihood.hypothesis_id, "likelihood.hypothesis_id")?;
                    if !likelihood.probability.is_finite()
                        || !(0.0..=1.0).contains(&likelihood.probability)
                    {
                        return Err(EvidenceError::InvalidProbability);
                    }
                    if likelihoods.insert(likelihood.hypothesis_id.as_str(), likelihood.probability).is_some() {
                        return Err(EvidenceError::DuplicateIdentifier("likelihood.hypothesis_id"));
                    }
                }
                if likelihoods.len() != problem.hypotheses.len()
                    || problem.hypotheses.iter().any(|h| !likelihoods.contains_key(h.hypothesis_id.as_str()))
                {
                    return Err(EvidenceError::IncompleteLikelihoodTable);
                }
                for (index, hypothesis) in problem.hypotheses.iter().enumerate() {
                    normalized[index] += likelihoods[hypothesis.hypothesis_id.as_str()];
                }
            }
            if normalized.iter().any(|sum| !sum.is_finite() || (*sum - 1.0).abs() > EPS) {
                return Err(EvidenceError::InvalidLikelihoodNormalization);
            }
        }
    }
    Ok(())
}

fn initial_posterior(problem: &ConditionalEvidenceProblemV1) -> Vec<BeliefEntryV1> {
    let mut result: Vec<_> = problem.hypotheses.iter().map(|h| BeliefEntryV1 {
        hypothesis_id: h.hypothesis_id.clone(),
        probability: h.prior,
    }).collect();
    result.sort_by(|a, b| a.hypothesis_id.cmp(&b.hypothesis_id));
    result
}

fn normalize_posterior(posterior: &[BeliefEntryV1]) -> Result<BTreeMap<&str, f64>, EvidenceError> {
    let mut result = BTreeMap::new();
    for entry in posterior {
        check_id(&entry.hypothesis_id, "posterior.hypothesis_id")?;
        if !entry.probability.is_finite() || entry.probability < 0.0
            || result.insert(entry.hypothesis_id.as_str(), entry.probability).is_some()
        {
            return Err(EvidenceError::InvalidPrior);
        }
    }
    let total: f64 = result.values().sum();
    if result.is_empty() || !total.is_finite() || (total - 1.0).abs() > EPS {
        return Err(EvidenceError::InvalidPrior);
    }
    Ok(result)
}

fn entropy_bits(posterior: &[BeliefEntryV1]) -> Result<f64, EvidenceError> {
    let map = normalize_posterior(posterior)?;
    let mut entropy = 0.0;
    for probability in map.values() {
        if *probability > 0.0 {
            entropy -= probability * probability.log2();
        }
    }
    if !entropy.is_finite() {
        Err(EvidenceError::ArithmeticOverflow)
    } else {
        Ok(entropy)
    }
}

fn shared_ancestors(
    current: &ConditionalActionV1,
    history: &[ObservedEvidenceV1],
    problem: &ConditionalEvidenceProblemV1,
) -> Result<Vec<String>, EvidenceError> {
    let current_set: BTreeSet<&str> = current.evidence_ancestor_sha256.iter().map(String::as_str).collect();
    let mut shared = BTreeSet::new();
    for prior in history {
        let prior_action = action(problem, &prior.action_id).ok_or(EvidenceError::UnknownAction)?;
        for ancestor in &prior_action.evidence_ancestor_sha256 {
            if current_set.contains(ancestor.as_str()) {
                shared.insert(ancestor.clone());
            }
        }
    }
    Ok(shared.into_iter().collect())
}

pub fn replay(request: &ReplayRequestV1) -> Result<ReplayEnvelopeV1, EvidenceError> {
    if request.schema_version != REPLAY_SCHEMA {
        return Err(EvidenceError::InvalidSchema);
    }
    check_id(&request.replay_id, "replay_id")?;
    validate_problem(&request.problem)?;
    if request.observations.is_empty() || request.observations.len() > MAX_ACTIONS {
        return Err(EvidenceError::ResourceLimit);
    }

    let mut posterior = initial_posterior(&request.problem);
    let mut history: Vec<ObservedEvidenceV1> = Vec::new();
    let mut used_actions = BTreeSet::new();
    let mut used_receipts = BTreeSet::new();
    let mut steps = Vec::new();
    let mut status = ReplayStatusV1::Completed;

    for (step_index, observed) in request.observations.iter().enumerate() {
        validate_observed_ref(observed)?;
        if !used_actions.insert(observed.action_id.as_str()) {
            return Err(EvidenceError::RepeatedAction);
        }
        if !used_receipts.insert(observed.observation_receipt_sha256.as_str()) {
            return Err(EvidenceError::DuplicateReceipt);
        }
        let action_model = action(&request.problem, &observed.action_id)
            .ok_or(EvidenceError::UnknownAction)?;
        if observed.action_implementation_sha256 != action_model.implementation_sha256 {
            return Err(EvidenceError::WrongImplementation);
        }
        if observed.action_configuration_sha256 != action_model.configuration_sha256 {
            return Err(EvidenceError::WrongConfiguration);
        }
        if observed.evidence_lineage_sha256 != action_model.evidence_lineage_sha256 {
            return Err(EvidenceError::WrongLineage);
        }
        if observed.conditional_model_sha256 != action_model.conditional_model_sha256 {
            return Err(EvidenceError::WrongConditionalModel);
        }
        let conditional = find_history_model(action_model, &history)
            .ok_or(EvidenceError::UnmodeledHistory)?;
        if conditional.history_sha256 != history_digest(&history)? {
            return Err(EvidenceError::HistoryDigestMismatch);
        }
        let outcome = conditional.outcomes.iter()
            .find(|outcome| outcome.outcome_id == observed.outcome_id)
            .ok_or(EvidenceError::UnknownOutcome)?;

        let posterior_map = normalize_posterior(&posterior)?;
        let mut likelihood_map = BTreeMap::new();
        for likelihood in &outcome.likelihoods {
            likelihood_map.insert(likelihood.hypothesis_id.as_str(), likelihood.probability);
        }
        let unnormalized: Vec<(String, f64)> = request.problem.hypotheses.iter().map(|hypothesis| {
            let prior = posterior_map.get(hypothesis.hypothesis_id.as_str()).copied().unwrap_or(0.0);
            let likelihood = likelihood_map.get(hypothesis.hypothesis_id.as_str()).copied().unwrap_or(0.0);
            (hypothesis.hypothesis_id.clone(), prior * likelihood)
        }).collect();
        let predictive_probability: f64 = unnormalized.iter().map(|(_, p)| *p).sum();
        let posterior_before = posterior.clone();

        if !predictive_probability.is_finite() {
            return Err(EvidenceError::ArithmeticOverflow);
        }
        if predictive_probability <= 0.0 {
            status = ReplayStatusV1::LikelihoodContradiction;
            steps.push(ConditionalStepReportV1 {
                step_index: step_index as u8,
                action_id: observed.action_id.clone(),
                outcome_id: observed.outcome_id.clone(),
                history_sha256: conditional.history_sha256.clone(),
                conditional_model_sha256: action_model.conditional_model_sha256.clone(),
                evidence_lineage_sha256: action_model.evidence_lineage_sha256.clone(),
                shared_ancestor_sha256: shared_ancestors(action_model, &history, &request.problem)?,
                predictive_probability: 0.0,
                posterior_before: posterior_before.clone(),
                posterior_after: posterior_before,
                realized_entropy_reduction_bits: 0.0,
            });
            break;
        }

        let mut posterior_after: Vec<_> = unnormalized.into_iter().map(|(hypothesis_id, p)| {
            BeliefEntryV1 {
                hypothesis_id,
                probability: p / predictive_probability,
            }
        }).collect();
        posterior_after.sort_by(|a, b| a.hypothesis_id.cmp(&b.hypothesis_id));
        let realized_entropy_reduction_bits =
            entropy_bits(&posterior_before)? - entropy_bits(&posterior_after)?;
        if !realized_entropy_reduction_bits.is_finite() {
            return Err(EvidenceError::ArithmeticOverflow);
        }
        steps.push(ConditionalStepReportV1 {
            step_index: step_index as u8,
            action_id: observed.action_id.clone(),
            outcome_id: observed.outcome_id.clone(),
            history_sha256: conditional.history_sha256.clone(),
            conditional_model_sha256: action_model.conditional_model_sha256.clone(),
            evidence_lineage_sha256: action_model.evidence_lineage_sha256.clone(),
            shared_ancestor_sha256: shared_ancestors(action_model, &history, &request.problem)?,
            predictive_probability,
            posterior_before,
            posterior_after: posterior_after.clone(),
            realized_entropy_reduction_bits,
        });
        posterior = posterior_after;
        history.push(observed.clone());
    }

    let payload = ConditionalReplayReportV1 {
        schema_version: REPORT_SCHEMA.to_owned(),
        replay_id: request.replay_id.clone(),
        task_id: request.problem.task_id.clone(),
        source_audio_sha256: request.problem.source_audio_sha256.clone(),
        status,
        steps,
        final_posterior: posterior,
        final_history_sha256: history_digest(&history)?,
        claim_boundary: "Posterior updates use the exact history-conditional likelihood row. This evaluator never multiplies marginal action likelihoods by default. Shared ancestor overlap is a dependency warning, not a statistical proof of correlation or independence. Actual observation receipts must already be validated by their owning runtime authority. The reported entropy change is realized, not ex-ante EVSI.".to_owned(),
    };
    let bytes = serde_json::to_vec(&payload).map_err(|_| EvidenceError::JsonSerialization)?;
    Ok(ReplayEnvelopeV1 {
        report: payload,
        report_sha256: sha256(&bytes),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Debug, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct FixtureV1 {
        schema_version: String,
        duplicate_probe: ReplayRequestV1,
        shared_noise_correlated: ReplayRequestV1,
        complementary_independent: ReplayRequestV1,
    }

    fn fixture() -> FixtureV1 {
        serde_json::from_str(include_str!(
            "../../../benchmarks/mel/fixtures/mel-hear-024-dependence-known-answers-v0-1.json"
        )).expect("dependence fixtures must parse")
    }

    #[test]
    fn exact_duplicate_probe_has_zero_incremental_information() {
        let fixture = fixture();
        let report = replay(&fixture.duplicate_probe).unwrap();
        assert_eq!(report.report.status, ReplayStatusV1::Completed);
        assert_eq!(report.report.steps.len(), 2);
        assert!((report.report.steps[1].realized_entropy_reduction_bits).abs() < EPS);
        assert!((report.report.final_posterior[0].probability - 0.8).abs() < 1.0e-9);
        assert!(report.report.steps[1].shared_ancestor_sha256.len() >= 2);
    }

    #[test]
    fn shared_noise_conditional_model_prevents_independent_double_counting() {
        let fixture = fixture();
        let report = replay(&fixture.shared_noise_correlated).unwrap();
        let p0 = report.report.final_posterior.iter()
            .find(|entry| entry.hypothesis_id == "h0").unwrap().probability;
        // Exact conditional result gives 0.8260869; treating B as an independent
        // marginal repeat would give 0.9411764 and overstate the evidence.
        assert!((p0 - (0.8 * 0.95) / (0.8 * 0.95 + 0.2 * 0.8)).abs() < 1.0e-9);
        assert!(p0 < 0.90);
    }

    #[test]
    fn complementary_independent_probes_retain_their_legitimate_information() {
        let fixture = fixture();
        let report = replay(&fixture.complementary_independent).unwrap();
        assert_eq!(report.report.status, ReplayStatusV1::Completed);
        assert_eq!(report.report.final_posterior[0].probability, 1.0);
        assert_eq!(report.report.final_posterior[1].probability, 0.0);
        assert_eq!(report.report.final_posterior[2].probability, 0.0);
        assert_eq!(report.report.final_posterior[3].probability, 0.0);
    }

    #[test]
    fn missing_exact_history_never_falls_back_to_marginal_independence() {
        let mut request = fixture().shared_noise_correlated;
        request.observations[0].outcome_id = "other_outcome".to_owned();
        assert_eq!(replay(&request).unwrap_err(), EvidenceError::UnmodeledHistory);
    }

    #[test]
    fn model_mutation_without_digest_update_is_rejected() {
        let mut request = fixture().duplicate_probe;
        request.problem.actions[0].histories[0].outcomes[0].likelihoods[0].probability = 0.7;
        assert_eq!(
            replay(&request).unwrap_err(),
            EvidenceError::InvalidModelDigest("conditional_model_sha256")
        );
    }

    #[test]
    fn repeated_action_is_rejected() {
        let mut request = fixture().duplicate_probe;
        request.observations[1] = request.observations[0].clone();
        assert_eq!(replay(&request).unwrap_err(), EvidenceError::RepeatedAction);
    }

    #[test]
    fn observation_implementation_substitution_is_rejected() {
        let mut request = fixture().duplicate_probe;
        request.observations[0].action_implementation_sha256 =
            "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff".to_owned();
        assert_eq!(replay(&request).unwrap_err(), EvidenceError::WrongImplementation);
    }

    #[test]
    fn history_receipt_replay_is_rejected() {
        let mut request = fixture().duplicate_probe;
        request.observations[1].observation_receipt_sha256 =
            request.observations[0].observation_receipt_sha256.clone();
        assert_eq!(replay(&request).unwrap_err(), EvidenceError::DuplicateReceipt);
    }

    #[test]
    fn impossible_observation_is_retained_as_contradiction_without_renormalization() {
        let mut request = fixture().duplicate_probe;
        request.observations[1].outcome_id = "impossible".to_owned();
        let report = replay(&request).unwrap();
        assert_eq!(report.report.status, ReplayStatusV1::LikelihoodContradiction);
        assert_eq!(report.report.steps.len(), 2);
        assert_eq!(report.report.final_posterior, report.report.steps[1].posterior_before);
    }

    #[test]
    fn action_ancestor_order_must_be_canonical_and_digest_bound() {
        let mut problem = fixture().duplicate_probe.problem;
        problem.actions[0].evidence_ancestor_sha256.reverse();
        assert_eq!(
            validate_problem(&problem).unwrap_err(),
            EvidenceError::InvalidLineage("evidence_ancestor_sha256")
        );
    }

    #[test]
    fn conditional_history_digest_mismatch_is_rejected() {
        let mut problem = fixture().duplicate_probe.problem;
        problem.actions[1].histories[1].history_sha256 =
            "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff".to_owned();
        assert_eq!(validate_problem(&problem).unwrap_err(), EvidenceError::InvalidModelDigest("conditional_model_sha256"));
    }

    #[test]
    fn deterministic_replay_digest_is_stable() {
        let request = fixture().shared_noise_correlated;
        assert_eq!(replay(&request).unwrap(), replay(&request).unwrap());
    }

    #[test]
    fn unknown_fields_reject_during_deserialization() {
        let mut value: serde_json::Value = serde_json::from_str(include_str!(
            "../../../benchmarks/mel/fixtures/mel-hear-024-dependence-known-answers-v0-1.json"
        )).unwrap();
        value["future_marginal_independence_override"] = serde_json::Value::Bool(true);
        assert!(serde_json::from_value::<FixtureV1>(value).is_err());
    }
}
