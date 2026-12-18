#!/usr/bin/env python3
"""Finite-trace epistemic checker for TOPO-ADAPT protocol-knowledge v0.1.

Standard-library only. This verifies a declared finite trace model; it is not a
network simulator, production protocol, or proof about traces omitted from the
manifest.
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any


class ProtocolModelError(ValueError):
    """Raised when a trace is malformed or violates the protocol contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ProtocolModelError(message)


# Formula evaluation is implemented over validated, finite protocol traces.
def validate_trace(
    trace: dict[str, Any],
    messages: dict[str, dict[str, Any]],
    agents: list[str],
) -> dict[str, Any]:
    trace_id = trace.get("id")
    _require(isinstance(trace_id, str) and trace_id, "trace_id_missing")
    events = trace.get("events")
    _require(isinstance(events, list), f"events_not_list:{trace_id}")

    sent: dict[str, dict[str, Any]] = {}
    delivered: set[str] = set()
    received_by_agent: dict[str, set[str]] = {agent: set() for agent in agents}
    last_time = -1

    for index, event in enumerate(events):
        _require(isinstance(event, dict), f"event_not_object:{trace_id}:{index}")
        kind = event.get("kind")
        message_id = event.get("message_id")
        time = event.get("time")
        _require(kind in {"send", "deliver"}, f"unsupported_event_kind:{trace_id}:{index}")
        _require(message_id in messages, f"unknown_message:{trace_id}:{message_id}")
        _require(isinstance(time, int) and not isinstance(time, bool), f"invalid_time:{trace_id}:{index}")
        _require(time > last_time, f"event_time_not_strictly_increasing:{trace_id}:{index}")
        last_time = time
        message = messages[message_id]
        expected_actor = message["sender"] if kind == "send" else message["recipient"]
        _require(
            event.get("actor") == expected_actor,
            f"event_actor_mismatch:{trace_id}:{message_id}:{kind}",
        )

        if kind == "send":
            _require(message_id not in sent, f"duplicate_send:{trace_id}:{message_id}")
            sender = message.get("sender")
            _require(sender in agents, f"invalid_sender:{trace_id}:{message_id}")
            prerequisite = message.get("requires_received")
            if prerequisite is not None:
                _require(
                    prerequisite in received_by_agent[sender],
                    f"send_before_prerequisite:{trace_id}:{message_id}:{prerequisite}",
                )
            sent[message_id] = event
        else:
            _require(message_id in sent, f"delivery_before_send:{trace_id}:{message_id}")
            _require(message_id not in delivered, f"duplicate_delivery:{trace_id}:{message_id}")
            _require(
                time > sent[message_id]["time"],
                f"delivery_not_after_send:{trace_id}:{message_id}",
            )
            recipient = message.get("recipient")
            _require(recipient in agents, f"invalid_recipient:{trace_id}:{message_id}")
            delivered.add(message_id)
            received_by_agent[recipient].add(message_id)

    sent_cost = sum(int(messages[mid]["debit_units"]) for mid in sent)
    return {
        "trace_id": trace_id,
        "sent": sent,
        "delivered": delivered,
        "received_by_agent": received_by_agent,
        "sent_message_count": len(sent),
        "delivered_message_count": len(delivered),
        "resource_debit_units": sent_cost,
    }


def build_local_view(
    agent: str,
    trace: dict[str, Any],
    messages: dict[str, dict[str, Any]],
) -> tuple[tuple[Any, ...], ...]:
    """Return only events locally observable to `agent`; omit trace/evaluator IDs."""
    view: list[tuple[Any, ...]] = []
    for event in trace["events"]:
        message = messages[event["message_id"]]
        visible = (
            event["kind"] == "send" and message["sender"] == agent
        ) or (
            event["kind"] == "deliver" and message["recipient"] == agent
        )
        if visible:
            # Logical event time is checker-only; no synchronized clock is assumed.
            view.append((event["kind"], event["message_id"]))
    return tuple(view)


def atom_value(
    atom: str,
    trace_model: dict[str, Any],
    trace_index: int,
    messages: dict[str, dict[str, Any]],
) -> bool:
    _require(atom in trace_model["atoms"], f"unknown_atom:{atom}")
    proposition = trace_model["atoms"][atom]
    if proposition["kind"] == "message_delivered":
        message_id = proposition["message_id"]
        recipient = proposition["recipient"]
        _require(message_id in messages, f"atom_unknown_message:{message_id}")
        return message_id in trace_model["validated"][trace_index]["delivered"] and (
            messages[message_id]["recipient"] == recipient
        )
    raise ProtocolModelError(f"unsupported_atom_kind:{proposition['kind']}")


def equivalent(
    agent: str,
    left_index: int,
    right_index: int,
    trace_model: dict[str, Any],
) -> bool:
    return trace_model["views"][agent][left_index] == trace_model["views"][agent][right_index]


def _component(
    start_index: int,
    agents: list[str],
    trace_model: dict[str, Any],
) -> set[int]:
    """Connected component under the union of group-member indistinguishability."""
    seen = {start_index}
    queue = deque([start_index])
    while queue:
        current = queue.popleft()
        for agent in agents:
            for candidate in range(len(trace_model["traces"])):
                if candidate not in seen and equivalent(agent, current, candidate, trace_model):
                    seen.add(candidate)
                    queue.append(candidate)
    return seen


def evaluate_formula(
    formula: dict[str, Any],
    trace_index: int,
    trace_model: dict[str, Any],
    messages: dict[str, dict[str, Any]],
) -> bool:
    _require(isinstance(formula, dict) and len(formula) == 1, "formula_must_have_one_operator")
    operator, argument = next(iter(formula.items()))
    if operator == "atom":
        return atom_value(argument, trace_model, trace_index, messages)
    if operator == "not":
        return not evaluate_formula(argument, trace_index, trace_model, messages)
    if operator == "and":
        _require(isinstance(argument, list), "and_requires_list")
        return all(evaluate_formula(item, trace_index, trace_model, messages) for item in argument)
    if operator == "knows":
        agent = argument.get("agent")
        _require(agent in trace_model["agents"], f"unknown_knowledge_agent:{agent}")
        subformula = argument.get("formula")
        return all(
            evaluate_formula(subformula, candidate, trace_model, messages)
            for candidate in range(len(trace_model["traces"]))
            if equivalent(agent, trace_index, candidate, trace_model)
        )
    if operator == "common_knowledge":
        group = argument.get("agents")
        _require(isinstance(group, list) and group, "common_knowledge_requires_agents")
        _require(all(agent in trace_model["agents"] for agent in group), "unknown_common_knowledge_agent")
        subformula = argument.get("formula")
        return all(
            evaluate_formula(subformula, candidate, trace_model, messages)
            for candidate in _component(trace_index, group, trace_model)
        )
    raise ProtocolModelError(f"unsupported_formula_operator:{operator}")


def verify_manifest(document: dict[str, Any]) -> list[dict[str, Any]]:
    _require(
        document.get("schema_version") == "topo_adapt_epistemic_protocol_known_answers_v0_1",
        "unsupported_schema_version",
    )
    agents = document.get("agents")
    _require(isinstance(agents, list) and len(agents) >= 2 and len(set(agents)) == len(agents), "invalid_agents")
    messages = document.get("messages")
    _require(isinstance(messages, dict) and messages, "messages_missing")
    traces = document.get("traces")
    _require(isinstance(traces, list) and traces, "traces_missing")
    trace_ids = [trace.get("id") for trace in traces]
    _require(len(set(trace_ids)) == len(trace_ids), "duplicate_trace_ids")

    validated = [validate_trace(trace, messages, agents) for trace in traces]
    views = {
        agent: [build_local_view(agent, trace, messages) for trace in traces]
        for agent in agents
    }
    trace_model = {
        "agents": agents,
        "traces": traces,
        "atoms": document.get("atomic_propositions", {}),
        "validated": validated,
        "views": views,
    }

    budget = document.get("resource_budget", {})
    limit = budget.get("limit_units")
    reserve = budget.get("minimum_terminal_reserve_units")
    _require(isinstance(limit, int) and isinstance(reserve, int) and 0 <= reserve <= limit, "invalid_resource_budget")

    formulas = document.get("formulas", {})
    reports: list[dict[str, Any]] = []
    for index, trace in enumerate(traces):
        expected = trace.get("expected", {})
        report: dict[str, Any] = {"trace_id": trace["id"]}
        for label, formula in formulas.items():
            report[label] = evaluate_formula(formula, index, trace_model, messages)
        for atom in trace_model["atoms"]:
            report[atom] = atom_value(atom, trace_model, index, messages)

        validation = validated[index]
        debit = validation["resource_debit_units"]
        remaining = limit - debit
        report.update({
            "sent_message_count": validation["sent_message_count"],
            "delivered_message_count": validation["delivered_message_count"],
            "resource_debit_units": debit,
            "terminal_remaining_units": remaining,
            "reserve_preserved": debit <= limit and remaining >= reserve,
        })

        for key, expected_value in expected.items():
            _require(key in report, f"unknown_expected_field:{trace['id']}:{key}")
            _require(report[key] == expected_value, f"known_answer_mismatch:{trace['id']}:{key}:got={report[key]}:expected={expected_value}")
        reports.append(report)
    return reports


def verify_manifest_json(payload: str) -> list[dict[str, Any]]:
    try:
        document = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ProtocolModelError(f"manifest_json_parse:{exc}") from exc
    _require(isinstance(document, dict), "manifest_root_must_be_object")
    return verify_manifest(document)


def main() -> int:
    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "protocol_knowledge_known_answers_v0_1.json"
    reports = verify_manifest_json(fixture.read_text(encoding="utf-8"))
    print(json.dumps(reports, indent=2, sort_keys=True))
    print(f"PASS: {len(reports)} finite protocol traces verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
