//! Bounded two-stage decentralized local-history verifier for TOPO-ADAPT.
//!
//! This module consumes the v0.1 fixture manifest. It verifies frozen local
//! policies over every listed initial world and every declared delivery trace.
//! It does not implement arbitrary-horizon policy synthesis, a production
//! communication runtime, or an industrial assurance claim.

use serde_json::Value;

pub const MULTISTEP_FIXTURE_JSON: &str =
    include_str!("../fixtures/decentralized_multistep_known_answers_v0_1.json");

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultiStepProtocolResult {
    pub fixture_id: String,
    pub protocol_id: String,
    pub policy_input_valid: bool,
    pub robust_viable: bool,
    pub policy_exhaustion_stage: Option<u64>,
    pub service_admissible_at_exhaustion: Option<bool>,
    pub worst_case_total_debit_units: Option<u64>,
    pub terminal_remaining_units: Option<u64>,
    pub failure_reason: Option<String>,
    pub rejection_reason: Option<String>,
}

fn field<'a>(value: &'a Value, key: &str) -> Result<&'a Value, String> {
    value
        .get(key)
        .ok_or_else(|| format!("missing_json_field:{key}"))
}

fn string_field<'a>(value: &'a Value, key: &str) -> Result<&'a str, String> {
    field(value, key)?
        .as_str()
        .ok_or_else(|| format!("json_field_not_string:{key}"))
}

fn u64_field(value: &Value, key: &str) -> Result<u64, String> {
    field(value, key)?
        .as_u64()
        .ok_or_else(|| format!("json_field_not_u64:{key}"))
}

fn bool_field(value: &Value, key: &str) -> Result<bool, String> {
    field(value, key)?
        .as_bool()
        .ok_or_else(|| format!("json_field_not_bool:{key}"))
}

fn array_field<'a>(value: &'a Value, key: &str) -> Result<&'a [Value], String> {
    field(value, key)?
        .as_array()
        .map(|items| items.as_slice())
        .ok_or_else(|| format!("json_field_not_array:{key}"))
}

fn table_lookup<'a>(
    policy: &'a Value,
    table_name: &str,
    history: &str,
) -> Result<&'a Value, String> {
    field(field(policy, table_name)?, history)
        .map_err(|_| format!("missing_policy_entry:{table_name}:{history}"))
}

fn policy_action(
    policy: &Value,
    history: &str,
    agent: &str,
    stage: u64,
) -> Result<String, String> {
    table_lookup(policy, "action_by_history", history)?
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| {
            format!("missing_local_action:agent={agent}:stage={stage}:history={history}")
        })
}

fn find_message<'a>(
    messages: &'a [Value],
    message_id: &str,
) -> Option<&'a Value> {
    messages
        .iter()
        .find(|message| message.get("id").and_then(Value::as_str) == Some(message_id))
}

fn find_stage_zero_transition<'a>(
    rows: &'a [Value],
    world_id: &str,
    action_a: &str,
    action_b: &str,
) -> Option<&'a Value> {
    rows.iter().find(|row| {
        row.get("world").and_then(Value::as_str) == Some(world_id)
            && row
                .get("actions")
                .and_then(|actions| actions.get("A"))
                .and_then(Value::as_str)
                == Some(action_a)
            && row
                .get("actions")
                .and_then(|actions| actions.get("B"))
                .and_then(Value::as_str)
                == Some(action_b)
    })
}

fn find_stage_one_transition<'a>(
    rows: &'a [Value],
    world_id: &str,
    state_id: &str,
    action_a: &str,
    action_b: &str,
) -> Option<&'a Value> {
    rows.iter().find(|row| {
        row.get("world").and_then(Value::as_str) == Some(world_id)
            && row.get("state").and_then(Value::as_str) == Some(state_id)
            && row
                .get("actions")
                .and_then(|actions| actions.get("A"))
                .and_then(Value::as_str)
                == Some(action_a)
            && row
                .get("actions")
                .and_then(|actions| actions.get("B"))
                .and_then(Value::as_str)
                == Some(action_b)
    })
}

fn invalid_policy_result(
    fixture_id: &str,
    protocol_id: &str,
    reason: &str,
) -> MultiStepProtocolResult {
    MultiStepProtocolResult {
        fixture_id: fixture_id.to_owned(),
        protocol_id: protocol_id.to_owned(),
        policy_input_valid: false,
        robust_viable: false,
        policy_exhaustion_stage: None,
        service_admissible_at_exhaustion: None,
        worst_case_total_debit_units: None,
        terminal_remaining_units: None,
        failure_reason: None,
        rejection_reason: Some(reason.to_owned()),
    }
}

fn nonviable_at_stage_one(
    fixture_id: &str,
    protocol_id: &str,
    trace_id: Option<&str>,
    service_admissible: bool,
) -> MultiStepProtocolResult {
    let _ = trace_id;
    MultiStepProtocolResult {
        fixture_id: fixture_id.to_owned(),
        protocol_id: protocol_id.to_owned(),
        policy_input_valid: true,
        robust_viable: false,
        policy_exhaustion_stage: Some(1),
        service_admissible_at_exhaustion: Some(service_admissible),
        worst_case_total_debit_units: None,
        terminal_remaining_units: None,
        failure_reason: None,
        rejection_reason: None,
    }
}

/// Verify one frozen local-policy tuple against every listed world and every
/// declared delivery trace. Message debit is charged when sent, even if lost
/// or late. A positive result requires all finite outcomes to be admissible.
pub fn verify_protocol(
    fixture: &Value,
    protocol: &Value,
) -> Result<MultiStepProtocolResult, String> {
    let fixture_id = string_field(fixture, "id")?.to_owned();
    let protocol_id = string_field(protocol, "id")?.to_owned();

    let contract = field(fixture, "policy_input_contract")?;
    let forbidden_fields = array_field(contract, "forbidden_policy_fields")?;
    let forbidden_sources = array_field(contract, "forbidden_sources")?;

    let policies = field(protocol, "local_policy")?;
    for agent_id in ["A", "B"] {
        let agent_policy = field(policies, agent_id)?;
        let policy_object = agent_policy
            .as_object()
            .ok_or_else(|| format!("policy_not_object:{agent_id}"))?;

        for policy_field in policy_object.keys() {
            if forbidden_fields
                .iter()
                .any(|forbidden| forbidden.as_str() == Some(policy_field.as_str()))
            {
                return Ok(invalid_policy_result(
                    &fixture_id,
                    &protocol_id,
                    "forbidden_policy_input:evaluator_only_world_id",
                ));
            }
            if policy_field != "action_by_history" && policy_field != "message_by_history" {
                return Ok(invalid_policy_result(
                    &fixture_id,
                    &protocol_id,
                    "unsupported_policy_field",
                ));
            }
        }

        for table_name in ["action_by_history", "message_by_history"] {
            if let Some(table) = agent_policy.get(table_name) {
                let table = table
                    .as_object()
                    .ok_or_else(|| format!("policy_table_not_object:{agent_id}:{table_name}"))?;
                for history in table.keys() {
                    if forbidden_sources.iter().any(|source| {
                        source
                            .as_str()
                            .map(|needle| history.contains(needle))
                            .unwrap_or(false)
                    }) {
                        return Ok(invalid_policy_result(
                            &fixture_id,
                            &protocol_id,
                            "forbidden_policy_input:evaluator_only_world_id",
                        ));
                    }
                }
            }
        }
    }

    let policy_a = field(policies, "A")?;
    let policy_b = field(policies, "B")?;
    let worlds = array_field(fixture, "worlds")?;
    let stage_zero_rows = array_field(fixture, "stage_0_joint_transitions")?;
    let stage_one_rows = array_field(fixture, "stage_1_joint_transitions")?;
    let messages = array_field(fixture, "message_templates")?;
    let budget = field(fixture, "resource_budget")?;
    let limit_units = u64_field(budget, "limit_units")?;
    let minimum_reserve_units = u64_field(budget, "minimum_terminal_reserve_units")?;
    let action_cost_per_agent_per_stage =
        u64_field(budget, "action_cost_units_per_agent_per_stage")?;
    let horizon = u64_field(fixture, "horizon")?;
    let action_debit = action_cost_per_agent_per_stage
        .checked_mul(2)
        .and_then(|value| value.checked_mul(horizon))
        .ok_or_else(|| "action_debit_overflow".to_string())?;
    let decision_deadline = u64_field(field(fixture, "decision_deadlines")?, "stage_1")?;
    let delivery_traces = array_field(protocol, "delivery_traces")?;
    if delivery_traces.is_empty() {
        return Err(format!("protocol_has_no_delivery_traces:{protocol_id}"));
    }

    let mut maximum_total_debit = 0_u64;
    for world in worlds {
        let world_id = string_field(world, "evaluator_only_world_id")?;
        let stage_zero_histories = field(world, "stage0_histories")?;
        let history_a_zero = string_field(stage_zero_histories, "A")?;
        let history_b_zero = string_field(stage_zero_histories, "B")?;
        let action_a_zero = policy_action(policy_a, history_a_zero, "A", 0)?;
        let action_b_zero = policy_action(policy_b, history_b_zero, "B", 0)?;

        let Some(stage_zero) = find_stage_zero_transition(
            stage_zero_rows,
            world_id,
            &action_a_zero,
            &action_b_zero,
        ) else {
            return Ok(MultiStepProtocolResult {
                fixture_id,
                protocol_id,
                policy_input_valid: true,
                robust_viable: false,
                policy_exhaustion_stage: Some(0),
                service_admissible_at_exhaustion: None,
                worst_case_total_debit_units: None,
                terminal_remaining_units: None,
                failure_reason: None,
                rejection_reason: None,
            });
        };
        if !bool_field(stage_zero, "all_outcomes_admissible")? {
            return Ok(MultiStepProtocolResult {
                fixture_id,
                protocol_id,
                policy_input_valid: true,
                robust_viable: false,
                policy_exhaustion_stage: Some(0),
                service_admissible_at_exhaustion: None,
                worst_case_total_debit_units: None,
                terminal_remaining_units: None,
                failure_reason: None,
                rejection_reason: None,
            });
        }
        if string_field(stage_zero, "successor")? != string_field(world, "stage1_state")? {
            return Err(format!("stage_zero_successor_mismatch:{world_id}"));
        }
        let stage_zero_debit = u64_field(stage_zero, "resource_debit_units")?;

        let stage_one_histories = field(world, "stage1_histories")?;
        let history_a_one = string_field(stage_one_histories, "A")?;
        let history_b_one = string_field(stage_one_histories, "B")?;
        let selected_message_value =
            table_lookup(policy_a, "message_by_history", history_a_one)?;
        let selected_message_id = if selected_message_value.is_null() {
            None
        } else {
            Some(
                selected_message_value
                    .as_str()
                    .ok_or_else(|| "message_policy_value_must_be_string_or_null".to_string())?,
            )
        };

        let selected_message = match selected_message_id {
            Some(message_id) => {
                let Some(message) = find_message(messages, message_id) else {
                    return Err(format!("unknown_message:{message_id}"));
                };
                if string_field(message, "sender")? != "A"
                    || string_field(message, "recipient")? != "B"
                    || u64_field(message, "stage")? != 1
                {
                    return Err(format!("unsupported_message_route_or_stage:{message_id}"));
                }
                Some(message)
            }
            None => None,
        };

        for delivery_trace in delivery_traces {
            let trace_id = string_field(delivery_trace, "id")?;
            let events = array_field(delivery_trace, "events")?;
            if selected_message.is_none() && !events.is_empty() {
                return Err(format!("delivery_event_without_selected_message:{trace_id}"));
            }
            if selected_message.is_some() && events.len() != 1 {
                return Err(format!("incomplete_delivery_trace:{trace_id}"));
            }

            let mut payload = "none".to_owned();
            let mut message_debit = 0_u64;
            if let Some(message) = selected_message {
                let message_id = string_field(message, "id")?;
                let event = &events[0];
                if string_field(event, "message_id")? != message_id {
                    return Err(format!("delivery_event_for_unselected_message:{trace_id}"));
                }
                let status = string_field(event, "status")?;
                if !["delivered", "dropped", "delayed", "stale"].contains(&status) {
                    return Err(format!("unsupported_delivery_status:{status}"));
                }
                message_debit = u64_field(message, "resource_debit_units")?;
                if status == "delivered" {
                    let delivery_time = field(event, "delivery_time_units")?
                        .as_u64()
                        .ok_or_else(|| "delivered_event_missing_valid_timestamp".to_string())?;
                    let expiry_time = u64_field(message, "expiry_time_units")?;
                    if delivery_time <= decision_deadline && delivery_time <= expiry_time {
                        let payload_map = field(message, "payload_by_sender_local_history")?;
                        payload = string_field(payload_map, history_a_one)?.to_owned();
                    }
                }
            }

            let receiver_history = format!("{history_b_one}/received:{payload}");
            let action_a_one = policy_action(policy_a, history_a_one, "A", 1)?;
            let action_b_one = policy_action(policy_b, &receiver_history, "B", 1)?;
            let stage_one_state = string_field(world, "stage1_state")?;
            let service_state = field(fixture, "stage_1_service_state")?;
            let service_admissible =
                bool_field(field(service_state, stage_one_state)?, "currently_service_admissible")?;

            let Some(stage_one) = find_stage_one_transition(
                stage_one_rows,
                world_id,
                stage_one_state,
                &action_a_one,
                &action_b_one,
            ) else {
                return Ok(nonviable_at_stage_one(
                    &fixture_id,
                    &protocol_id,
                    Some(trace_id),
                    service_admissible,
                ));
            };

            let outcomes = array_field(stage_one, "outcomes")?;
            if outcomes.is_empty() {
                return Err(format!("transition_without_outcomes:{world_id}:{trace_id}"));
            }
            let mut maximum_disturbance_debit = 0_u64;
            for outcome in outcomes {
                if !bool_field(outcome, "terminal_admissible")? {
                    return Ok(MultiStepProtocolResult {
                        fixture_id,
                        protocol_id,
                        policy_input_valid: true,
                        robust_viable: false,
                        policy_exhaustion_stage: None,
                        service_admissible_at_exhaustion: Some(service_admissible),
                        worst_case_total_debit_units: None,
                        terminal_remaining_units: None,
                        failure_reason: Some("inadmissible_terminal_outcome".to_string()),
                        rejection_reason: None,
                    });
                }
                maximum_disturbance_debit =
                    maximum_disturbance_debit.max(u64_field(outcome, "resource_debit_units")?);
            }

            let total_debit = action_debit
                .checked_add(message_debit)
                .and_then(|value| value.checked_add(stage_zero_debit))
                .and_then(|value| value.checked_add(maximum_disturbance_debit))
                .ok_or_else(|| "total_resource_debit_overflow".to_string())?;
            let remaining = limit_units.saturating_sub(total_debit);
            if total_debit > limit_units || remaining < minimum_reserve_units {
                return Ok(MultiStepProtocolResult {
                    fixture_id,
                    protocol_id,
                    policy_input_valid: true,
                    robust_viable: false,
                    policy_exhaustion_stage: None,
                    service_admissible_at_exhaustion: Some(service_admissible),
                    worst_case_total_debit_units: Some(total_debit),
                    terminal_remaining_units: Some(remaining),
                    failure_reason: Some("protected_reserve_or_budget_breach".to_string()),
                    rejection_reason: None,
                });
            }
            maximum_total_debit = maximum_total_debit.max(total_debit);
        }
    }

    Ok(MultiStepProtocolResult {
        fixture_id,
        protocol_id,
        policy_input_valid: true,
        robust_viable: true,
        policy_exhaustion_stage: None,
        service_admissible_at_exhaustion: None,
        worst_case_total_debit_units: Some(maximum_total_debit),
        terminal_remaining_units: Some(limit_units - maximum_total_debit),
        failure_reason: None,
        rejection_reason: None,
    })
}

/// Parse and check all known-answer cases. Synthesis-specific expected fields
/// are deliberately ignored: this module verifies the supplied frozen policy.
pub fn verify_manifest_json(json: &str) -> Result<Vec<MultiStepProtocolResult>, String> {
    let document: Value =
        serde_json::from_str(json).map_err(|error| format!("manifest_json_parse:{error}"))?;
    if string_field(&document, "schema_version")?
        != "topo_adapt_multistep_decentralized_known_answers_v0_1"
    {
        return Err("unsupported_multistep_manifest_schema".to_string());
    }

    let mut reports = Vec::new();
    for fixture in array_field(&document, "fixtures")? {
        if u64_field(fixture, "horizon")? != 2 {
            return Err("rust_multistep_v0_1_requires_horizon_two".to_string());
        }
        let fixture_id = string_field(fixture, "id")?;
        for protocol in array_field(fixture, "protocol_cases")? {
            let result = verify_protocol(fixture, protocol)?;
            let expected = field(protocol, "expected")?;
            for (key, expected_value) in expected
                .as_object()
                .ok_or_else(|| format!("expected_not_object:{fixture_id}"))?
            {
                if key.starts_with("synthesis_") {
                    continue;
                }
                let matched = match key.as_str() {
                    "policy_input_valid" => expected_value.as_bool() == Some(result.policy_input_valid),
                    "robust_viable" => expected_value.as_bool() == Some(result.robust_viable),
                    "policy_exhaustion_stage" => {
                        if expected_value.is_null() {
                            result.policy_exhaustion_stage.is_none()
                        } else {
                            expected_value.as_u64() == result.policy_exhaustion_stage
                        }
                    }
                    "service_admissible_at_exhaustion" => {
                        if expected_value.is_null() {
                            result.service_admissible_at_exhaustion.is_none()
                        } else {
                            expected_value.as_bool() == result.service_admissible_at_exhaustion
                        }
                    }
                    "worst_case_total_debit_units" => {
                        if expected_value.is_null() {
                            result.worst_case_total_debit_units.is_none()
                        } else {
                            expected_value.as_u64() == result.worst_case_total_debit_units
                        }
                    }
                    "terminal_remaining_units" => {
                        if expected_value.is_null() {
                            result.terminal_remaining_units.is_none()
                        } else {
                            expected_value.as_u64() == result.terminal_remaining_units
                        }
                    }
                    "failure_reason" => {
                        expected_value.as_str() == result.failure_reason.as_deref()
                    }
                    "rejection_reason" => {
                        expected_value.as_str() == result.rejection_reason.as_deref()
                    }
                    _ => return Err(format!("unsupported_expected_field:{key}")),
                };
                if !matched {
                    return Err(format!(
                        "known_answer_mismatch:{fixture_id}:{}:{key}",
                        result.protocol_id
                    ));
                }
            }
            reports.push(result);
        }
    }
    Ok(reports)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn committed_multi_step_fixture_matches_all_frozen_policy_labels() {
        let reports = verify_manifest_json(MULTISTEP_FIXTURE_JSON).expect("known answers");
        assert_eq!(reports.len(), 7);
    }

    #[test]
    fn timely_one_bit_disclosure_is_admitted_and_resource_receipt_is_exact() {
        let reports = verify_manifest_json(MULTISTEP_FIXTURE_JSON).expect("known answers");
        let report = reports
            .iter()
            .find(|report| report.protocol_id == "one_bit_before_deadline")
            .expect("timely disclosure case");
        assert!(report.policy_input_valid);
        assert!(report.robust_viable);
        assert_eq!(report.worst_case_total_debit_units, Some(5));
        assert_eq!(report.terminal_remaining_units, Some(3));
    }

    #[test]
    fn cap_exhaustion_is_a_synthesis_result_not_a_frozen_policy_failure() {
        let reports = verify_manifest_json(MULTISTEP_FIXTURE_JSON).expect("known answers");
        let report = reports
            .iter()
            .find(|report| report.protocol_id == "verified_policy_exists_but_synthesis_cap_exhausts")
            .expect("cap control");
        assert!(report.robust_viable);
    }

    #[test]
    fn no_message_late_message_and_packet_loss_exhaust_local_policy() {
        let reports = verify_manifest_json(MULTISTEP_FIXTURE_JSON).expect("known answers");
        for protocol_id in [
            "no_message",
            "same_bit_after_deadline",
            "delivery_is_not_guaranteed",
        ] {
            let report = reports
                .iter()
                .find(|report| report.protocol_id == protocol_id)
                .expect("protocol case");
            assert!(!report.robust_viable, "{protocol_id}");
            assert_eq!(report.policy_exhaustion_stage, Some(1));
            assert_eq!(report.service_admissible_at_exhaustion, Some(true));
        }
    }

    #[test]
    fn evaluator_hidden_world_policy_field_is_rejected() {
        let reports = verify_manifest_json(MULTISTEP_FIXTURE_JSON).expect("known answers");
        let report = reports
            .iter()
            .find(|report| report.protocol_id == "hidden_world_cheat_rejected")
            .expect("hidden world control");
        assert!(!report.policy_input_valid);
        assert!(!report.robust_viable);
        assert_eq!(
            report.rejection_reason.as_deref(),
            Some("forbidden_policy_input:evaluator_only_world_id")
        );
    }

    #[test]
    fn early_resource_debit_cannot_spend_the_protected_recovery_reserve() {
        let reports = verify_manifest_json(MULTISTEP_FIXTURE_JSON).expect("known answers");
        let report = reports
            .iter()
            .find(|report| {
                report.protocol_id == "timely_disclosure_but_early_cost_breaches_reserve"
            })
            .expect("reserve control");
        assert!(!report.robust_viable);
        assert_eq!(report.worst_case_total_debit_units, Some(7));
        assert_eq!(report.terminal_remaining_units, Some(1));
        assert_eq!(
            report.failure_reason.as_deref(),
            Some("protected_reserve_or_budget_breach")
        );
    }

    #[test]
    fn adding_an_adverse_terminal_outcome_rejects_the_positive_fixture() {
        let mut document: Value =
            serde_json::from_str(MULTISTEP_FIXTURE_JSON).expect("fixture json");
        let outcomes = document["fixtures"][0]["stage_1_joint_transitions"][0]["outcomes"]
            .as_array_mut()
            .expect("outcomes array");
        outcomes.push(serde_json::json!({
            "disturbance_id": "mutation_adverse",
            "terminal_state": "terminal_bad",
            "terminal_admissible": false,
            "resource_debit_units": 0
        }));
        let mutated = serde_json::to_string(&document).expect("serialize mutation");
        assert!(verify_manifest_json(&mutated).is_err());
    }

    #[test]
    fn a_message_expired_before_delivery_cannot_refine_receiver_history() {
        let mut document: Value =
            serde_json::from_str(MULTISTEP_FIXTURE_JSON).expect("fixture json");
        document["fixtures"][0]["message_templates"][0]["expiry_time_units"] =
            serde_json::json!(0);
        document["fixtures"][0]["protocol_cases"][1]["delivery_traces"][0]["events"][0]
            ["delivery_time_units"] = serde_json::json!(1);
        let mutated = serde_json::to_string(&document).expect("serialize mutation");
        assert!(verify_manifest_json(&mutated).is_err());
    }

    #[test]
    fn stage_zero_transition_must_match_declared_stage_one_world() {
        let mut document: Value =
            serde_json::from_str(MULTISTEP_FIXTURE_JSON).expect("fixture json");
        document["fixtures"][0]["stage_0_joint_transitions"][0]["successor"] =
            serde_json::json!("wrong_stage");
        let mutated = serde_json::to_string(&document).expect("serialize mutation");
        assert!(verify_manifest_json(&mutated).is_err());
    }

    #[test]
    fn delivered_message_without_timestamp_is_rejected_as_malformed() {
        let mut document: Value =
            serde_json::from_str(MULTISTEP_FIXTURE_JSON).expect("fixture json");
        document["fixtures"][0]["protocol_cases"][1]["delivery_traces"][0]["events"][0]
            ["delivery_time_units"] = Value::Null;
        let mutated = serde_json::to_string(&document).expect("serialize mutation");
        assert!(verify_manifest_json(&mutated).is_err());
    }
}
