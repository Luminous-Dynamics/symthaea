#!/usr/bin/env python3
"""Independent standard-library verifier for bounded TOPO-ADAPT fixtures.

This is a test/reference tool, not a controller or production runtime. It checks
whether the authored local policy tables are actually executable using only
local histories and delivered messages across every declared world and channel
trace in the v0.1 two-stage fixture schema.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
from typing import Any

SCHEMA = "topo_adapt_multistep_decentralized_known_answers_v0_1"
ALLOWED_DELIVERY = {"delivered", "dropped", "delayed", "stale"}


class FixtureError(ValueError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise FixtureError(message)


def _policy_input_valid(fixture: dict[str, Any], protocol: dict[str, Any]) -> tuple[bool, str | None]:
    contract = fixture["policy_input_contract"]
    forbidden = set(contract["forbidden_policy_fields"])
    forbidden_sources = set(contract.get("forbidden_sources", []))
    policies = protocol["local_policy"]
    for agent_id, policy in policies.items():
        bad = sorted(forbidden.intersection(policy.keys()))
        if bad:
            return False, "forbidden_policy_input:evaluator_only_world_id"
        unknown = set(policy.keys()) - {"action_by_history", "message_by_history"}
        if unknown:
            return False, f"unsupported_policy_fields:{','.join(sorted(unknown))}"
        for table_name in ("action_by_history", "message_by_history"):
            table = policy.get(table_name, {})
            _require(isinstance(table, dict), f"{agent_id}.{table_name} must be an object")
            for history_key in table:
                _require(isinstance(history_key, str) and history_key,
                         f"{agent_id}.{table_name} has an empty/non-string history key")
                if any(source in history_key for source in forbidden_sources):
                    return False, "forbidden_policy_input:evaluator_only_world_id"
    return True, None


def _lookup_action(policy: dict[str, Any], history: str, agent_id: str, stage: int) -> str:
    table = policy.get("action_by_history", {})
    action = table.get(history)
    _require(isinstance(action, str) and action,
             f"missing_local_action:agent={agent_id}:stage={stage}:history={history}")
    return action


def evaluate_protocol(fixture: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    valid, reason = _policy_input_valid(fixture, protocol)
    if not valid:
        return {
            "policy_input_valid": False,
            "robust_viable": False,
            "rejection_reason": reason,
        }

    worlds = fixture["worlds"]
    stage0_rows = fixture["stage_0_joint_transitions"]
    stage1_rows = fixture["stage_1_joint_transitions"]
    messages = {m["id"]: m for m in fixture["message_templates"]}
    budgets = fixture["resource_budget"]
    action_cost_per_agent_per_stage = budgets["action_cost_units_per_agent_per_stage"]
    action_debit = action_cost_per_agent_per_stage * 2 * fixture["horizon"]
    deadline = fixture["decision_deadlines"]["stage_1"]

    max_debit = 0
    for world in worlds:
        world_id = world["evaluator_only_world_id"]
        h0a = world["stage0_histories"]["A"]
        h0b = world["stage0_histories"]["B"]
        p_a = protocol["local_policy"]["A"]
        p_b = protocol["local_policy"]["B"]
        a0 = _lookup_action(p_a, h0a, "A", 0)
        b0 = _lookup_action(p_b, h0b, "B", 0)
        stage0 = next((row for row in stage0_rows
                       if row["world"] == world_id
                       and row["actions"] == {"A": a0, "B": b0}), None)
        if stage0 is None or not stage0["all_outcomes_admissible"]:
            return {"policy_input_valid": True, "robust_viable": False,
                    "failed_at_stage": 0}

        h1a = world["stage1_histories"]["A"]
        h1b = world["stage1_histories"]["B"]
        message_id = p_a.get("message_by_history", {}).get(h1a)
        message = messages.get(message_id) if message_id is not None else None
        if message_id is not None and message is None:
            raise FixtureError(f"unknown_message:{message_id}")
        if message is not None:
            _require(message["sender"] == "A" and message["recipient"] == "B"
                     and message["stage"] == 1,
                     f"unsupported_message_route_or_stage:{message_id}")

        delivery_traces = protocol.get("delivery_traces", [])
        _require(isinstance(delivery_traces, list) and delivery_traces,
                 f"protocol_has_no_delivery_traces:{protocol['id']}")
        for trace in delivery_traces:
            events = trace.get("events", [])
            _require(isinstance(events, list), "delivery trace events must be a list")
            if message is None:
                _require(not events, f"unmatched_delivery_event_without_sender_message:trace={trace['id']}")
            else:
                _require(all(e.get("message_id") == message_id for e in events),
                         f"delivery_event_for_unselected_message:trace={trace['id']}")
            matching = [e for e in events if message is not None and e.get("message_id") == message_id]
            _require(len(matching) <= 1,
                     f"multiple_events_for_message:{message_id}:trace={trace['id']}")
            _require(message is None or len(matching) == 1,
                     f"incomplete_delivery_trace:{message_id}:trace={trace['id']}")
            payload = "none"
            message_debit = 0
            if message is not None:
                # Sending consumes the declared resource even if the message is
                # dropped or arrives after the decision deadline.
                message_debit = int(message["resource_debit_units"])
                if matching:
                    event = matching[0]
                    _require(event.get("status") in ALLOWED_DELIVERY,
                             f"unknown_delivery_status:{event.get('status')}")
                    if event.get("status") == "delivered":
                        _require(event.get("delivery_time_units") is not None
                                 and event["delivery_time_units"] >= 0,
                                 f"delivered_event_missing_valid_timestamp:{message_id}")
                    delivered_on_time = (
                        event.get("status") == "delivered"
                        and event["delivery_time_units"] <= deadline
                    )
                    if delivered_on_time:
                        payload = message["payload_by_sender_local_history"].get(h1a, "none")
                        _require(payload != "none", f"message_payload_missing:{message_id}:{h1a}")

            # Receiver's local history changes only after actual timely delivery.
            h1b_received = f"{h1b}/received:{payload}"
            a1 = _lookup_action(p_a, h1a, "A", 1)
            b1 = _lookup_action(p_b, h1b_received, "B", 1)
            transition = next((row for row in stage1_rows
                               if row["world"] == world_id
                               and row["state"] == world["stage1_state"]
                               and row["actions"] == {"A": a1, "B": b1}), None)
            service_ok_now = fixture["stage_1_service_state"][world["stage1_state"]]["currently_service_admissible"]
            if transition is None:
                return {
                    "policy_input_valid": True,
                    "robust_viable": False,
                    "policy_exhaustion_stage": 1,
                    "service_admissible_at_exhaustion": service_ok_now,
                    "failed_trace": trace["id"],
                    "failed_world": world_id,
                }

            outcomes = transition.get("outcomes", [])
            _require(bool(outcomes), f"transition_without_outcomes:{world_id}")
            if any(not outcome["terminal_admissible"] for outcome in outcomes):
                return {"policy_input_valid": True, "robust_viable": False,
                        "failed_at_stage": 1, "failed_trace": trace["id"],
                        "failed_world": world_id}

            disturbance_debit = max(int(o["resource_debit_units"]) for o in outcomes)
            total_debit = (action_debit + message_debit + disturbance_debit
                           + int(stage0.get("resource_debit_units", 0)))
            max_debit = max(max_debit, total_debit)
            if (total_debit > budgets["limit_units"]
                    or budgets["limit_units"] - total_debit < budgets["minimum_terminal_reserve_units"]):
                return {"policy_input_valid": True, "robust_viable": False,
                        "failure_reason": "protected_reserve_or_budget_breach",
                        "failed_trace": trace["id"], "failed_world": world_id,
                        "worst_case_total_debit_units": total_debit}

    return {
        "policy_input_valid": True,
        "robust_viable": True,
        "policy_exhaustion_stage": None,
        "worst_case_total_debit_units": max_debit,
        "terminal_remaining_units": budgets["limit_units"] - max_debit,
    }



def synthesize_protocol(fixture: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    """Exhaustively synthesize the bounded two-agent/two-stage policy class.

    The search is restricted to sender A, one declared message template per
    stage-1 local history, and deterministic local-history policy tables.
    Every candidate is admitted only by evaluate_protocol(), the separate
    fixed-policy universal-trace verifier above. This is a tiny-game reference,
    not a general Dec-POMDP planner or runtime controller.
    """
    allowed_message_ids = protocol.get("allowed_message_ids", [])
    messages = {message["id"]: message for message in fixture["message_templates"]}
    _require(set(allowed_message_ids).issubset(messages), "synthesis_uses_unknown_message")
    _require(len(allowed_message_ids) <= 1,
             "v0.1_synthesis_supports_at_most_one_message_template")
    for message_id in allowed_message_ids:
        message = messages[message_id]
        _require(message["sender"] == "A" and message["recipient"] == "B"
                 and message["stage"] == 1,
                 f"unsupported_synthesis_message_route:{message_id}")

    worlds = fixture["worlds"]
    agents = {agent["id"]: agent for agent in fixture["agents"]}
    a0_histories = sorted({world["stage0_histories"]["A"] for world in worlds})
    b0_histories = sorted({world["stage0_histories"]["B"] for world in worlds})
    a1_histories = sorted({world["stage1_histories"]["A"] for world in worlds})
    b1_bases = sorted({world["stage1_histories"]["B"] for world in worlds})

    possible_payloads = sorted({
        payload
        for message_id in allowed_message_ids
        for payload in messages[message_id]["payload_by_sender_local_history"].values()
    })
    b1_histories = sorted({
        f"{base}/received:{payload}"
        for base in b1_bases
        for payload in ["none", *possible_payloads]
    })

    a0_actions = agents["A"]["actions_by_stage"]["0"]
    b0_actions = agents["B"]["actions_by_stage"]["0"]
    a1_actions = agents["A"]["actions_by_stage"]["1"]
    b1_actions = agents["B"]["actions_by_stage"]["1"]
    message_choices = [None, *allowed_message_ids]
    candidate_cap = int(protocol.get("synthesis_candidate_cap", 5000))
    _require(candidate_cap > 0, "synthesis_candidate_cap_must_be_positive")
    examined = 0

    for a0_values in product(a0_actions, repeat=len(a0_histories)):
        a0_table = dict(zip(a0_histories, a0_values))
        for b0_values in product(b0_actions, repeat=len(b0_histories)):
            b0_table = dict(zip(b0_histories, b0_values))
            for a1_values in product(a1_actions, repeat=len(a1_histories)):
                a1_table = dict(zip(a1_histories, a1_values))
                for message_values in product(message_choices, repeat=len(a1_histories)):
                    message_table = dict(zip(a1_histories, message_values))
                    for b1_values in product(b1_actions, repeat=len(b1_histories)):
                        b1_table = dict(zip(b1_histories, b1_values))
                        if examined >= candidate_cap:
                            return {
                                "search_complete": False,
                                "robust_viable": None,
                                "disposition": "UNKNOWN_CAP_EXHAUSTED",
                                "candidates_examined": examined,
                            }
                        examined += 1
                        candidate = dict(protocol)
                        candidate["local_policy"] = {
                            "A": {
                                "action_by_history": {**a0_table, **a1_table},
                                "message_by_history": message_table,
                            },
                            "B": {
                                "action_by_history": {**b0_table, **b1_table},
                            },
                        }
                        result = evaluate_protocol(fixture, candidate)
                        if result.get("policy_input_valid") and result.get("robust_viable"):
                            return {
                                "search_complete": True,
                                "robust_viable": True,
                                "disposition": "VERIFIED_WITNESS_FOUND",
                                "candidates_examined": examined,
                                "witness": candidate["local_policy"],
                                "verification": result,
                            }

    return {
        "search_complete": True,
        "robust_viable": False,
        "disposition": "NO_POLICY_IN_DECLARED_CLASS",
        "candidates_examined": examined,
    }

def verify_document(document: dict[str, Any]) -> list[dict[str, Any]]:
    _require(document.get("schema_version") == SCHEMA, "unsupported_schema_version")
    results: list[dict[str, Any]] = []
    for fixture in document.get("fixtures", []):
        _require(fixture.get("horizon") == 2,
                 f"this reference verifier only supports horizon=2: {fixture.get('id')}")
        for protocol in fixture.get("protocol_cases", []):
            actual = evaluate_protocol(fixture, protocol)
            expected = protocol["expected"]
            for field, expected_value in expected.items():
                if field in {"synthesis_expected_robust_viable", "synthesis_expected_disposition"}:
                    continue
                _require(actual.get(field) == expected_value,
                         f"known_answer_mismatch:{fixture['id']}:{protocol['id']}:{field}:"
                         f"expected={expected_value!r}:actual={actual.get(field)!r}")
            synthesis_result = None
            if ("synthesis_expected_robust_viable" in expected
                    or "synthesis_expected_disposition" in expected):
                synthesis_result = synthesize_protocol(fixture, protocol)
                if "synthesis_expected_disposition" in expected:
                    _require(synthesis_result["disposition"] == expected["synthesis_expected_disposition"],
                             f"synthesis_disposition_mismatch:{fixture['id']}:{protocol['id']}")
                    if expected["synthesis_expected_disposition"] == "UNKNOWN_CAP_EXHAUSTED":
                        _require(not synthesis_result["search_complete"],
                                 f"synthesis_expected_unknown_but_completed:{fixture['id']}:{protocol['id']}")
                else:
                    _require(synthesis_result["search_complete"],
                             f"synthesis_cap_exhausted:{fixture['id']}:{protocol['id']}")
                    _require(synthesis_result["robust_viable"] == expected["synthesis_expected_robust_viable"],
                             f"synthesis_known_answer_mismatch:{fixture['id']}:{protocol['id']}")
            synthesis_witness = (synthesis_result.get("witness")
                                 if synthesis_result and synthesis_result.get("search_complete") else None)
            witness_digest = None
            if synthesis_witness is not None:
                canonical_witness = json.dumps(synthesis_witness, sort_keys=True, separators=(",", ":"))
                witness_digest = hashlib.sha256(canonical_witness.encode("utf-8")).hexdigest()
            results.append({"fixture": fixture["id"], "protocol": protocol["id"],
                            "expected_viable": expected["robust_viable"],
                            "actual_viable": actual["robust_viable"],
                            "synthesized_viable": (synthesis_result["robust_viable"] if synthesis_result and synthesis_result["search_complete"] else None),
                            "synthesis_disposition": (synthesis_result["disposition"] if synthesis_result else None),
                            "synthesis_candidates_examined": (synthesis_result["candidates_examined"] if synthesis_result else None),
                            "synthesis_witness": synthesis_witness,
                            "synthesis_witness_sha256": witness_digest,
                            "synthesis_verification": (synthesis_result.get("verification") if synthesis_result else None),
                            "policy_input_valid": actual["policy_input_valid"],
                            "match": True})
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path,
                        help="path to decentralized_multistep_known_answers_v0_1.json")
    args = parser.parse_args()
    try:
        document = json.loads(args.fixture.read_text(encoding="utf-8"))
        results = verify_document(document)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, FixtureError) as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, indent=2))
        return 1
    print(json.dumps({"status": "PASS_REFERENCE_FIXTURE_CHECK",
                      "fixture_file": str(args.fixture),
                      "protocol_cases_checked": len(results),
                      "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
