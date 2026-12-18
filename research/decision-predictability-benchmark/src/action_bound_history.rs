//! Action-, configuration-, calibration-, and lineage-bound sequential evidence.
//!
//! This adapter composes the generic exact-prefix posterior in the history
//! module. It does not implement a second likelihood engine or a second planner.
//!
//! The caller must resolve and independently verify the action, execution,
//! observation, calibration, and authority receipts before constructing a
//! replay request. The digests below bind the declarations used by this
//! evaluator; digest syntax and equality are not authentication or proof that
//! a referenced artifact is trustworthy.

use crate::StateModel;
use crate::history::{
    HistoryConditionalEvidenceModel, HistoryEvidenceError, HistoryPosterior, ObservedSignal,
    posterior_after_history,
};
use std::collections::{BTreeMap, BTreeSet};

pub const ACTION_BOUND_SCHEMA_V1: &str = "mel-hear-024-action-bound-evidence-v0.1";
pub const ACTION_BOUND_REPLAY_SCHEMA_V1: &str = "mel-hear-024-action-bound-replay-v0.1";
pub const ACTION_BOUND_REPORT_SCHEMA_V1: &str = "mel-hear-024-action-bound-report-v0.1";

const MAX_ACTIONS: usize = 64;
const MAX_OBSERVATIONS: usize = 64;
const MAX_HISTORY_ROWS: usize = 4_096;
const MAX_HISTORY_DEPTH: usize = 64;
const MAX_ID_BYTES: usize = 128;

/// Immutable identity of one selectable measurement action.
///
/// action_id is unique within a problem and is also the channel key used by
/// the generic history-conditional likelihood table. A materially different
/// window, feature, model, calibration, or configuration is a different
/// action identity and must receive a different action ID.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeasurementActionV1 {
    pub action_id: String,
    pub source_artifact_sha256: String,
    pub implementation_sha256: String,
    pub configuration_sha256: String,
    pub input_artifact_sha256: String,
    pub input_support_sha256: String,
    pub result_schema_sha256: String,
    pub measurement_model_sha256: String,
    pub calibration_scope_id: String,
    pub calibration_receipt_sha256: String,
    pub evidence_lineage_sha256: String,
}

/// Problem-side model and source binding.
///
/// The conditional model's rows use each action's action_id as
/// HistoryConditionalRow.channel_id. History prefixes therefore refer to
/// exact ordered action IDs and outcome IDs, not display names or generic
/// feature-family labels.
#[derive(Clone, Debug, PartialEq)]
pub struct ActionBoundEvidenceProblemV1 {
    pub schema_version: String,
    pub task_id: String,
    pub source_artifact_sha256: String,
    pub conditional_likelihood_model_sha256: String,
    pub states: Vec<StateModel>,
    pub actions: Vec<MeasurementActionV1>,
    pub conditional_model: HistoryConditionalEvidenceModel,
}

/// One actual measurement result, already checked by the owning authority
/// layer before it is passed to this evaluator.
///
/// The action-declaration fields are repeated deliberately: replay verifies
/// that the executed action is exactly the catalogued action. Receipt
/// digests are references to independently verified records, not signatures
/// that this module verifies itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActionObservationV1 {
    pub action_id: String,
    pub source_artifact_sha256: String,
    pub outcome_id: String,
    pub implementation_sha256: String,
    pub configuration_sha256: String,
    pub input_artifact_sha256: String,
    pub input_support_sha256: String,
    pub result_schema_sha256: String,
    pub measurement_model_sha256: String,
    pub calibration_scope_id: String,
    pub calibration_receipt_sha256: String,
    pub evidence_lineage_sha256: String,
    pub conditional_likelihood_model_sha256: String,
    pub action_execution_receipt_sha256: String,
    pub observation_receipt_sha256: String,
    pub authority_verification_receipt_sha256: String,
    pub result_artifact_sha256: String,
}

/// Replay input. Observations are in the order actually acquired.
#[derive(Clone, Debug, PartialEq)]
pub struct ActionBoundReplayRequestV1 {
    pub schema_version: String,
    pub replay_id: String,
    pub problem: ActionBoundEvidenceProblemV1,
    pub observations: Vec<ActionObservationV1>,
}

/// Auditable record of one replayed, action-bound observation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActionObservationTraceV1 {
    pub step_index: u8,
    pub action_id: String,
    pub source_artifact_sha256: String,
    pub outcome_id: String,
    pub implementation_sha256: String,
    pub configuration_sha256: String,
    pub input_artifact_sha256: String,
    pub input_support_sha256: String,
    pub measurement_model_sha256: String,
    pub calibration_receipt_sha256: String,
    pub evidence_lineage_sha256: String,
    pub conditional_likelihood_model_sha256: String,
    pub action_execution_receipt_sha256: String,
    pub observation_receipt_sha256: String,
    pub authority_verification_receipt_sha256: String,
    pub result_artifact_sha256: String,
}

/// Report from the generic history engine plus the exact action/receipt chain.
#[derive(Clone, Debug, PartialEq)]
pub struct ActionBoundReplayReportV1 {
    pub schema_version: String,
    pub replay_id: String,
    pub task_id: String,
    pub source_artifact_sha256: String,
    pub conditional_likelihood_model_sha256: String,
    pub observation_trace: Vec<ActionObservationTraceV1>,
    pub posterior: HistoryPosterior,
    pub claim_boundary: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ActionBoundEvidenceError {
    InvalidSchema,
    InvalidIdentifier(&'static str),
    InvalidDigest(&'static str),
    ResourceLimit(&'static str),
    DuplicateAction(String),
    UnknownAction(String),
    DuplicateReceipt(&'static str),
    ActionBindingMismatch {
        action_id: String,
        field: &'static str,
    },
    WrongConditionalLikelihoodModel,
    InvalidHistoryReference {
        action_id: String,
        prior_action_id: String,
    },
    RepeatedHistoryAction(String),
    History(HistoryEvidenceError),
}

impl std::fmt::Display for ActionBoundEvidenceError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for ActionBoundEvidenceError {}

fn valid_identifier(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_ID_BYTES
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':'))
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn check_identifier(value: &str, field: &'static str) -> Result<(), ActionBoundEvidenceError> {
    if valid_identifier(value) {
        Ok(())
    } else {
        Err(ActionBoundEvidenceError::InvalidIdentifier(field))
    }
}

fn check_digest(value: &str, field: &'static str) -> Result<(), ActionBoundEvidenceError> {
    if valid_sha256(value) {
        Ok(())
    } else {
        Err(ActionBoundEvidenceError::InvalidDigest(field))
    }
}

fn action_by_id<'a>(
    problem: &'a ActionBoundEvidenceProblemV1,
    action_id: &str,
) -> Option<&'a MeasurementActionV1> {
    problem
        .actions
        .iter()
        .find(|action| action.action_id == action_id)
}

fn history_key(
    action_id: &str,
    history_prefix: &[ObservedSignal],
) -> (String, Vec<(String, String)>) {
    (
        action_id.to_owned(),
        history_prefix
            .iter()
            .map(|signal| (signal.channel_id.clone(), signal.outcome_id.clone()))
            .collect(),
    )
}

fn validate_action(
    action: &MeasurementActionV1,
    source_artifact_sha256: &str,
) -> Result<(), ActionBoundEvidenceError> {
    check_identifier(&action.action_id, "action_id")?;
    check_identifier(&action.calibration_scope_id, "calibration_scope_id")?;
    check_digest(&action.source_artifact_sha256, "source_artifact_sha256")?;
    if action.source_artifact_sha256 != source_artifact_sha256 {
        return Err(ActionBoundEvidenceError::ActionBindingMismatch {
            action_id: action.action_id.clone(),
            field: "source_artifact_sha256",
        });
    }
    check_digest(&action.implementation_sha256, "implementation_sha256")?;
    check_digest(&action.configuration_sha256, "configuration_sha256")?;
    check_digest(&action.input_artifact_sha256, "input_artifact_sha256")?;
    check_digest(&action.input_support_sha256, "input_support_sha256")?;
    check_digest(&action.result_schema_sha256, "result_schema_sha256")?;
    check_digest(&action.measurement_model_sha256, "measurement_model_sha256")?;
    check_digest(
        &action.calibration_receipt_sha256,
        "calibration_receipt_sha256",
    )?;
    check_digest(&action.evidence_lineage_sha256, "evidence_lineage_sha256")?;
    Ok(())
}

fn validate_observation_against_action(
    observation: &ActionObservationV1,
    action: &MeasurementActionV1,
    source_artifact_sha256: &str,
    conditional_likelihood_model_sha256: &str,
) -> Result<(), ActionBoundEvidenceError> {
    check_identifier(&observation.action_id, "observation.action_id")?;
    check_identifier(&observation.outcome_id, "observation.outcome_id")?;
    check_identifier(
        &observation.calibration_scope_id,
        "observation.calibration_scope_id",
    )?;

    for (value, field) in [
        (
            &observation.source_artifact_sha256,
            "source_artifact_sha256",
        ),
        (&observation.implementation_sha256, "implementation_sha256"),
        (&observation.configuration_sha256, "configuration_sha256"),
        (&observation.input_artifact_sha256, "input_artifact_sha256"),
        (&observation.input_support_sha256, "input_support_sha256"),
        (&observation.result_schema_sha256, "result_schema_sha256"),
        (
            &observation.measurement_model_sha256,
            "measurement_model_sha256",
        ),
        (
            &observation.calibration_receipt_sha256,
            "calibration_receipt_sha256",
        ),
        (
            &observation.evidence_lineage_sha256,
            "evidence_lineage_sha256",
        ),
        (
            &observation.conditional_likelihood_model_sha256,
            "conditional_likelihood_model_sha256",
        ),
        (
            &observation.action_execution_receipt_sha256,
            "action_execution_receipt_sha256",
        ),
        (
            &observation.observation_receipt_sha256,
            "observation_receipt_sha256",
        ),
        (
            &observation.authority_verification_receipt_sha256,
            "authority_verification_receipt_sha256",
        ),
        (
            &observation.result_artifact_sha256,
            "result_artifact_sha256",
        ),
    ] {
        check_digest(value, field)?;
    }

    if observation.source_artifact_sha256 != source_artifact_sha256
        || observation.source_artifact_sha256 != action.source_artifact_sha256
    {
        return Err(ActionBoundEvidenceError::ActionBindingMismatch {
            action_id: action.action_id.clone(),
            field: "source_artifact_sha256",
        });
    }
    if observation.action_id != action.action_id
        || observation.implementation_sha256 != action.implementation_sha256
    {
        return Err(ActionBoundEvidenceError::ActionBindingMismatch {
            action_id: action.action_id.clone(),
            field: "implementation_sha256",
        });
    }
    if observation.configuration_sha256 != action.configuration_sha256 {
        return Err(ActionBoundEvidenceError::ActionBindingMismatch {
            action_id: action.action_id.clone(),
            field: "configuration_sha256",
        });
    }
    if observation.input_artifact_sha256 != action.input_artifact_sha256 {
        return Err(ActionBoundEvidenceError::ActionBindingMismatch {
            action_id: action.action_id.clone(),
            field: "input_artifact_sha256",
        });
    }
    if observation.input_support_sha256 != action.input_support_sha256 {
        return Err(ActionBoundEvidenceError::ActionBindingMismatch {
            action_id: action.action_id.clone(),
            field: "input_support_sha256",
        });
    }
    if observation.result_schema_sha256 != action.result_schema_sha256 {
        return Err(ActionBoundEvidenceError::ActionBindingMismatch {
            action_id: action.action_id.clone(),
            field: "result_schema_sha256",
        });
    }
    if observation.measurement_model_sha256 != action.measurement_model_sha256 {
        return Err(ActionBoundEvidenceError::ActionBindingMismatch {
            action_id: action.action_id.clone(),
            field: "measurement_model_sha256",
        });
    }
    if observation.calibration_scope_id != action.calibration_scope_id
        || observation.calibration_receipt_sha256 != action.calibration_receipt_sha256
    {
        return Err(ActionBoundEvidenceError::ActionBindingMismatch {
            action_id: action.action_id.clone(),
            field: "calibration",
        });
    }
    if observation.evidence_lineage_sha256 != action.evidence_lineage_sha256 {
        return Err(ActionBoundEvidenceError::ActionBindingMismatch {
            action_id: action.action_id.clone(),
            field: "evidence_lineage_sha256",
        });
    }
    if observation.conditional_likelihood_model_sha256 != conditional_likelihood_model_sha256 {
        return Err(ActionBoundEvidenceError::WrongConditionalLikelihoodModel);
    }
    Ok(())
}

/// Validate the action catalogue and all declared conditional-history keys.
///
/// This is structural validation only. The external resolver must verify that
/// each referenced digest identifies the expected retained bytes/receipt and
/// that calibration and authority receipts were valid at measurement time.
pub fn validate_problem(
    problem: &ActionBoundEvidenceProblemV1,
) -> Result<(), ActionBoundEvidenceError> {
    if problem.schema_version != ACTION_BOUND_SCHEMA_V1 {
        return Err(ActionBoundEvidenceError::InvalidSchema);
    }
    check_identifier(&problem.task_id, "task_id")?;
    check_digest(&problem.source_artifact_sha256, "source_artifact_sha256")?;
    check_digest(
        &problem.conditional_likelihood_model_sha256,
        "conditional_likelihood_model_sha256",
    )?;
    if problem.actions.is_empty() || problem.actions.len() > MAX_ACTIONS {
        return Err(ActionBoundEvidenceError::ResourceLimit("actions"));
    }

    let mut action_ids = BTreeSet::new();
    for action in &problem.actions {
        validate_action(action, &problem.source_artifact_sha256)?;
        if !action_ids.insert(action.action_id.as_str()) {
            return Err(ActionBoundEvidenceError::DuplicateAction(
                action.action_id.clone(),
            ));
        }
    }

    if problem.conditional_model.rows.len() > MAX_HISTORY_ROWS {
        return Err(ActionBoundEvidenceError::ResourceLimit(
            "conditional_history_rows",
        ));
    }
    if problem
        .conditional_model
        .rows
        .iter()
        .any(|row| row.history_prefix.len() > MAX_HISTORY_DEPTH)
    {
        return Err(ActionBoundEvidenceError::ResourceLimit(
            "conditional_history_depth",
        ));
    }
    problem
        .conditional_model
        .validate(&problem.states)
        .map_err(ActionBoundEvidenceError::History)?;

    // Build an exact-prefix index once so validation is bounded by the
    // committed row count rather than rescanning every row per prefix item.
    let mut row_index: BTreeMap<
        (String, Vec<(String, String)>),
        &crate::history::HistoryConditionalRow,
    > = BTreeMap::new();
    for row in &problem.conditional_model.rows {
        row_index.insert(history_key(&row.channel_id, &row.history_prefix), row);
    }

    // Every conditional row is tied to a declared measurement action. Every
    // history reference must itself be a modeled, ordered observation.
    for row in &problem.conditional_model.rows {
        if action_by_id(problem, &row.channel_id).is_none() {
            return Err(ActionBoundEvidenceError::UnknownAction(
                row.channel_id.clone(),
            ));
        }
        let mut seen = BTreeSet::new();
        for (index, prior_signal) in row.history_prefix.iter().enumerate() {
            if prior_signal.channel_id == row.channel_id {
                return Err(ActionBoundEvidenceError::RepeatedHistoryAction(
                    prior_signal.channel_id.clone(),
                ));
            }
            if !seen.insert(prior_signal.channel_id.as_str()) {
                return Err(ActionBoundEvidenceError::RepeatedHistoryAction(
                    prior_signal.channel_id.clone(),
                ));
            }
            if action_by_id(problem, &prior_signal.channel_id).is_none() {
                return Err(ActionBoundEvidenceError::InvalidHistoryReference {
                    action_id: row.channel_id.clone(),
                    prior_action_id: prior_signal.channel_id.clone(),
                });
            }
            let prior_prefix = &row.history_prefix[..index];
            let prior_row = row_index
                .get(&history_key(&prior_signal.channel_id, prior_prefix))
                .copied()
                .ok_or_else(|| ActionBoundEvidenceError::InvalidHistoryReference {
                    action_id: row.channel_id.clone(),
                    prior_action_id: prior_signal.channel_id.clone(),
                })?;
            if !prior_row
                .outcomes
                .iter()
                .any(|outcome| outcome.outcome_id == prior_signal.outcome_id)
            {
                return Err(ActionBoundEvidenceError::InvalidHistoryReference {
                    action_id: row.channel_id.clone(),
                    prior_action_id: prior_signal.channel_id.clone(),
                });
            }
        }
    }
    Ok(())
}

/// Replay actual, already authority-verified observations using the generic
/// history-conditional posterior implementation.
///
/// No marginal-independence fallback is present. A missing exact history row,
/// action substitution, stale calibration binding, or receipt reuse rejects.
pub fn replay_action_bound_history(
    request: &ActionBoundReplayRequestV1,
) -> Result<ActionBoundReplayReportV1, ActionBoundEvidenceError> {
    if request.schema_version != ACTION_BOUND_REPLAY_SCHEMA_V1 {
        return Err(ActionBoundEvidenceError::InvalidSchema);
    }
    check_identifier(&request.replay_id, "replay_id")?;
    validate_problem(&request.problem)?;

    if request.observations.is_empty() || request.observations.len() > MAX_OBSERVATIONS {
        return Err(ActionBoundEvidenceError::ResourceLimit("observations"));
    }

    let mut used_actions = BTreeSet::new();
    let mut execution_receipts = BTreeSet::new();
    let mut observation_receipts = BTreeSet::new();
    let mut authority_receipts = BTreeSet::new();
    let mut all_receipts = BTreeSet::new();
    let mut signals = Vec::with_capacity(request.observations.len());
    let mut trace = Vec::with_capacity(request.observations.len());

    for (index, observation) in request.observations.iter().enumerate() {
        let action = action_by_id(&request.problem, &observation.action_id).ok_or_else(|| {
            ActionBoundEvidenceError::UnknownAction(observation.action_id.clone())
        })?;
        if !used_actions.insert(observation.action_id.as_str()) {
            return Err(ActionBoundEvidenceError::DuplicateAction(
                observation.action_id.clone(),
            ));
        }
        validate_observation_against_action(
            observation,
            action,
            &request.problem.source_artifact_sha256,
            &request.problem.conditional_likelihood_model_sha256,
        )?;

        if !execution_receipts.insert(observation.action_execution_receipt_sha256.as_str()) {
            return Err(ActionBoundEvidenceError::DuplicateReceipt(
                "action_execution_receipt_sha256",
            ));
        }
        if !observation_receipts.insert(observation.observation_receipt_sha256.as_str()) {
            return Err(ActionBoundEvidenceError::DuplicateReceipt(
                "observation_receipt_sha256",
            ));
        }
        if !authority_receipts.insert(observation.authority_verification_receipt_sha256.as_str()) {
            return Err(ActionBoundEvidenceError::DuplicateReceipt(
                "authority_verification_receipt_sha256",
            ));
        }
        for receipt in [
            observation.action_execution_receipt_sha256.as_str(),
            observation.observation_receipt_sha256.as_str(),
            observation.authority_verification_receipt_sha256.as_str(),
        ] {
            if !all_receipts.insert(receipt) {
                return Err(ActionBoundEvidenceError::DuplicateReceipt("receipt_digest"));
            }
        }

        signals.push(ObservedSignal {
            channel_id: observation.action_id.clone(),
            outcome_id: observation.outcome_id.clone(),
        });
        trace.push(ActionObservationTraceV1 {
            step_index: index as u8,
            action_id: observation.action_id.clone(),
            source_artifact_sha256: observation.source_artifact_sha256.clone(),
            outcome_id: observation.outcome_id.clone(),
            implementation_sha256: observation.implementation_sha256.clone(),
            configuration_sha256: observation.configuration_sha256.clone(),
            input_artifact_sha256: observation.input_artifact_sha256.clone(),
            input_support_sha256: observation.input_support_sha256.clone(),
            measurement_model_sha256: observation.measurement_model_sha256.clone(),
            calibration_receipt_sha256: observation.calibration_receipt_sha256.clone(),
            evidence_lineage_sha256: observation.evidence_lineage_sha256.clone(),
            conditional_likelihood_model_sha256: observation
                .conditional_likelihood_model_sha256
                .clone(),
            action_execution_receipt_sha256: observation.action_execution_receipt_sha256.clone(),
            observation_receipt_sha256: observation.observation_receipt_sha256.clone(),
            authority_verification_receipt_sha256: observation
                .authority_verification_receipt_sha256
                .clone(),
            result_artifact_sha256: observation.result_artifact_sha256.clone(),
        });
    }

    let posterior = posterior_after_history(
        &request.problem.states,
        &signals,
        &request.problem.conditional_model,
    )
    .map_err(ActionBoundEvidenceError::History)?;

    Ok(ActionBoundReplayReportV1 {
        schema_version: ACTION_BOUND_REPORT_SCHEMA_V1.to_owned(),
        replay_id: request.replay_id.clone(),
        task_id: request.problem.task_id.clone(),
        source_artifact_sha256: request.problem.source_artifact_sha256.clone(),
        conditional_likelihood_model_sha256: request
            .problem
            .conditional_likelihood_model_sha256
            .clone(),
        observation_trace: trace,
        posterior,
        claim_boundary: "This report structurally binds an exact ordered history to declared action, configuration, support, source, model, calibration, and externally verified receipt digests. The caller must independently resolve and verify those receipts. The generic history engine supplies the conditional posterior; this adapter does not prove musical correctness, statistical calibration, source authenticity, action authorization, calibration validity, or independence. No marginal-independence fallback is used.".to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::{HistoryConditionalRow, HistoryOutcomeLikelihood};
    use std::collections::BTreeMap;

    fn digest(ch: char) -> String {
        std::iter::repeat_n(ch, 64).collect()
    }

    fn states() -> Vec<StateModel> {
        vec![
            StateModel {
                state_id: "A".into(),
                prior_probability: 0.5,
                decision_loss: BTreeMap::new(),
            },
            StateModel {
                state_id: "B".into(),
                prior_probability: 0.5,
                decision_loss: BTreeMap::new(),
            },
        ]
    }

    fn action(id: &str, offset: u8) -> MeasurementActionV1 {
        let d = |n: u8| format!("{:064x}", n);
        MeasurementActionV1 {
            action_id: id.into(),
            source_artifact_sha256: digest('a'),
            implementation_sha256: d(offset + 1),
            configuration_sha256: d(offset + 2),
            input_artifact_sha256: digest('a'),
            input_support_sha256: d(offset + 3),
            result_schema_sha256: d(offset + 4),
            measurement_model_sha256: d(offset + 5),
            calibration_scope_id: format!("calibration-{id}"),
            calibration_receipt_sha256: d(offset + 6),
            evidence_lineage_sha256: d(offset + 7),
        }
    }

    fn outcome(id: &str, a: f64, b: f64) -> HistoryOutcomeLikelihood {
        HistoryOutcomeLikelihood {
            outcome_id: id.into(),
            probability_by_state: BTreeMap::from([("A".into(), a), ("B".into(), b)]),
        }
    }

    fn problem() -> ActionBoundEvidenceProblemV1 {
        let first = action("probe-a", 1);
        let second = action("probe-b", 11);
        let model = HistoryConditionalEvidenceModel {
            rows: vec![
                HistoryConditionalRow {
                    channel_id: first.action_id.clone(),
                    history_prefix: vec![],
                    outcomes: vec![outcome("positive", 0.9, 0.1), outcome("negative", 0.1, 0.9)],
                },
                HistoryConditionalRow {
                    channel_id: second.action_id.clone(),
                    history_prefix: vec![ObservedSignal {
                        channel_id: first.action_id.clone(),
                        outcome_id: "positive".into(),
                    }],
                    outcomes: vec![outcome("positive", 0.5, 0.5), outcome("negative", 0.5, 0.5)],
                },
            ],
        };
        ActionBoundEvidenceProblemV1 {
            schema_version: ACTION_BOUND_SCHEMA_V1.into(),
            task_id: "synthetic-audio-claim".into(),
            source_artifact_sha256: digest('a'),
            conditional_likelihood_model_sha256: digest('b'),
            states: states(),
            actions: vec![first, second],
            conditional_model: model,
        }
    }

    fn observation(
        action: &MeasurementActionV1,
        outcome_id: &str,
        offset: u8,
    ) -> ActionObservationV1 {
        let d = |n: u8| format!("{:064x}", n);
        ActionObservationV1 {
            action_id: action.action_id.clone(),
            source_artifact_sha256: action.source_artifact_sha256.clone(),
            outcome_id: outcome_id.into(),
            implementation_sha256: action.implementation_sha256.clone(),
            configuration_sha256: action.configuration_sha256.clone(),
            input_artifact_sha256: action.input_artifact_sha256.clone(),
            input_support_sha256: action.input_support_sha256.clone(),
            result_schema_sha256: action.result_schema_sha256.clone(),
            measurement_model_sha256: action.measurement_model_sha256.clone(),
            calibration_scope_id: action.calibration_scope_id.clone(),
            calibration_receipt_sha256: action.calibration_receipt_sha256.clone(),
            evidence_lineage_sha256: action.evidence_lineage_sha256.clone(),
            conditional_likelihood_model_sha256: digest('b'),
            action_execution_receipt_sha256: d(offset + 1),
            observation_receipt_sha256: d(offset + 2),
            authority_verification_receipt_sha256: d(offset + 3),
            result_artifact_sha256: d(offset + 4),
        }
    }

    #[test]
    fn valid_action_bound_history_reuses_generic_conditional_posterior() {
        let problem = problem();
        let observations = vec![
            observation(&problem.actions[0], "positive", 31),
            observation(&problem.actions[1], "positive", 41),
        ];
        let request = ActionBoundReplayRequestV1 {
            schema_version: ACTION_BOUND_REPLAY_SCHEMA_V1.into(),
            replay_id: "valid-replay".into(),
            problem,
            observations,
        };
        let report = replay_action_bound_history(&request).unwrap();
        assert_eq!(report.observation_trace.len(), 2);
        assert!((report.posterior.posterior_by_state["A"] - 0.9).abs() < 1.0e-12);
        assert!((report.posterior.posterior_by_state["B"] - 0.1).abs() < 1.0e-12);
    }

    #[test]
    fn changed_action_configuration_is_rejected() {
        let problem = problem();
        let mut observed = observation(&problem.actions[0], "positive", 31);
        observed.configuration_sha256 = digest('f');
        let request = ActionBoundReplayRequestV1 {
            schema_version: ACTION_BOUND_REPLAY_SCHEMA_V1.into(),
            replay_id: "configuration-substitution".into(),
            problem,
            observations: vec![observed],
        };
        assert!(matches!(
            replay_action_bound_history(&request),
            Err(ActionBoundEvidenceError::ActionBindingMismatch {
                field: "configuration_sha256",
                ..
            })
        ));
    }

    #[test]
    fn changed_calibration_receipt_is_rejected() {
        let problem = problem();
        let mut observed = observation(&problem.actions[0], "positive", 31);
        observed.calibration_receipt_sha256 = digest('f');
        let request = ActionBoundReplayRequestV1 {
            schema_version: ACTION_BOUND_REPLAY_SCHEMA_V1.into(),
            replay_id: "calibration-substitution".into(),
            problem,
            observations: vec![observed],
        };
        assert!(matches!(
            replay_action_bound_history(&request),
            Err(ActionBoundEvidenceError::ActionBindingMismatch {
                field: "calibration",
                ..
            })
        ));
    }

    #[test]
    fn changed_lineage_receipt_is_rejected() {
        let problem = problem();
        let mut observed = observation(&problem.actions[0], "positive", 31);
        observed.evidence_lineage_sha256 = digest('f');
        let request = ActionBoundReplayRequestV1 {
            schema_version: ACTION_BOUND_REPLAY_SCHEMA_V1.into(),
            replay_id: "lineage-substitution".into(),
            problem,
            observations: vec![observed],
        };
        assert!(matches!(
            replay_action_bound_history(&request),
            Err(ActionBoundEvidenceError::ActionBindingMismatch {
                field: "evidence_lineage_sha256",
                ..
            })
        ));
    }

    #[test]
    fn source_artifact_substitution_is_rejected_by_action_binding() {
        let problem = problem();
        let mut observed = observation(&problem.actions[0], "positive", 31);
        observed.input_artifact_sha256 = digest('f');
        let request = ActionBoundReplayRequestV1 {
            schema_version: ACTION_BOUND_REPLAY_SCHEMA_V1.into(),
            replay_id: "source-substitution".into(),
            problem,
            observations: vec![observed],
        };
        assert!(matches!(
            replay_action_bound_history(&request),
            Err(ActionBoundEvidenceError::ActionBindingMismatch {
                field: "input_artifact_sha256",
                ..
            })
        ));
    }

    #[test]
    fn each_receipt_class_must_be_unique() {
        let problem = problem();
        let mut first = observation(&problem.actions[0], "positive", 31);
        let mut second = observation(&problem.actions[1], "positive", 41);
        second.observation_receipt_sha256 = first.observation_receipt_sha256.clone();
        second.conditional_likelihood_model_sha256 = digest('b');
        first.conditional_likelihood_model_sha256 = digest('b');
        let request = ActionBoundReplayRequestV1 {
            schema_version: ACTION_BOUND_REPLAY_SCHEMA_V1.into(),
            replay_id: "duplicate-receipt".into(),
            problem,
            observations: vec![first, second],
        };
        assert_eq!(
            replay_action_bound_history(&request).unwrap_err(),
            ActionBoundEvidenceError::DuplicateReceipt("observation_receipt_sha256")
        );
    }

    #[test]
    fn receipt_digest_cannot_be_reused_across_receipt_classes() {
        let problem = problem();
        let mut observed = observation(&problem.actions[0], "positive", 31);
        observed.observation_receipt_sha256 = observed.action_execution_receipt_sha256.clone();
        let request = ActionBoundReplayRequestV1 {
            schema_version: ACTION_BOUND_REPLAY_SCHEMA_V1.into(),
            replay_id: "cross-class-receipt".into(),
            problem,
            observations: vec![observed],
        };
        assert_eq!(
            replay_action_bound_history(&request).unwrap_err(),
            ActionBoundEvidenceError::DuplicateReceipt("receipt_digest")
        );
    }

    #[test]
    fn same_action_cannot_be_replayed_twice_as_two_independent_measurements() {
        let problem = problem();
        let first = observation(&problem.actions[0], "positive", 31);
        let mut second = observation(&problem.actions[0], "positive", 41);
        second.action_execution_receipt_sha256 = digest('d');
        second.observation_receipt_sha256 = digest('e');
        second.authority_verification_receipt_sha256 = digest('1');
        let request = ActionBoundReplayRequestV1 {
            schema_version: ACTION_BOUND_REPLAY_SCHEMA_V1.into(),
            replay_id: "repeat-action".into(),
            problem,
            observations: vec![first, second],
        };
        assert_eq!(
            replay_action_bound_history(&request).unwrap_err(),
            ActionBoundEvidenceError::DuplicateAction("probe-a".into())
        );
    }

    #[test]
    fn changed_conditional_model_identity_is_rejected() {
        let problem = problem();
        let mut observed = observation(&problem.actions[0], "positive", 31);
        observed.conditional_likelihood_model_sha256 = digest('c');
        let request = ActionBoundReplayRequestV1 {
            schema_version: ACTION_BOUND_REPLAY_SCHEMA_V1.into(),
            replay_id: "conditional-model-substitution".into(),
            problem,
            observations: vec![observed],
        };
        assert_eq!(
            replay_action_bound_history(&request).unwrap_err(),
            ActionBoundEvidenceError::WrongConditionalLikelihoodModel
        );
    }

    #[test]
    fn unknown_action_in_conditional_model_is_rejected() {
        let mut problem = problem();
        problem.conditional_model.rows[1].channel_id = "unregistered-action".into();
        assert_eq!(
            validate_problem(&problem).unwrap_err(),
            ActionBoundEvidenceError::UnknownAction("unregistered-action".into())
        );
    }

    #[test]
    fn unmodeled_exact_history_fails_closed() {
        let mut problem = problem();
        problem.conditional_model.rows[1].history_prefix[0].outcome_id = "unknown-outcome".into();
        assert!(matches!(
            validate_problem(&problem),
            Err(ActionBoundEvidenceError::InvalidHistoryReference { .. })
        ));
    }

    #[test]
    fn changed_root_source_binding_is_rejected() {
        let mut problem = problem();
        problem.actions[0].source_artifact_sha256 = digest('f');
        assert!(matches!(
            validate_problem(&problem),
            Err(ActionBoundEvidenceError::ActionBindingMismatch {
                field: "source_artifact_sha256",
                ..
            })
        ));
    }

    #[test]
    fn self_referential_history_row_is_rejected() {
        let mut problem = problem();
        problem.conditional_model.rows.push(HistoryConditionalRow {
            channel_id: "probe-a".into(),
            history_prefix: vec![ObservedSignal {
                channel_id: "probe-a".into(),
                outcome_id: "positive".into(),
            }],
            outcomes: vec![outcome("positive", 0.5, 0.5), outcome("negative", 0.5, 0.5)],
        });
        assert_eq!(
            validate_problem(&problem).unwrap_err(),
            ActionBoundEvidenceError::RepeatedHistoryAction("probe-a".into())
        );
    }

    #[test]
    fn history_depth_is_bounded_before_indexing() {
        let mut problem = problem();
        problem.conditional_model.rows[1].history_prefix = (0..=MAX_HISTORY_DEPTH)
            .map(|_| ObservedSignal {
                channel_id: "probe-a".into(),
                outcome_id: "positive".into(),
            })
            .collect();
        assert_eq!(
            validate_problem(&problem).unwrap_err(),
            ActionBoundEvidenceError::ResourceLimit("conditional_history_depth")
        );
    }

    #[test]
    fn digest_encoding_is_strict_lowercase_sha256() {
        let mut problem = problem();
        problem.actions[0].configuration_sha256 = "F".repeat(64);
        assert_eq!(
            validate_problem(&problem).unwrap_err(),
            ActionBoundEvidenceError::InvalidDigest("configuration_sha256")
        );
    }
}
