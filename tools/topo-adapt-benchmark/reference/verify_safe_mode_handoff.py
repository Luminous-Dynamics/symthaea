#!/usr/bin/env python3
"""Finite KCRV-backed safe mode handoff checker.

Bounded reference model only: no transport, cryptographic authentication,
consensus, wall-clock liveness, controller runtime, or physical actuation.
"""
from __future__ import annotations
import itertools
import json
from pathlib import Path
from typing import Any
from verify_three_agent_kcrv import canonical_digest, validate_model, verify_policy

class ModeHandoffError(ValueError):
    pass

def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ModeHandoffError(reason)

def projection_digest(manifest: dict[str, Any], projection_id: str) -> str:
    item = manifest["projection_catalog"][projection_id]
    return canonical_digest({
        "schema_version": manifest["schema_version"],
        "projection_id": projection_id,
        "allowed_actions": item["allowed_actions"],
    })

def _catalog_payload(manifest: dict[str, Any]) -> dict[str, Any]:
    return {"projection_catalog": manifest["projection_catalog"],
            "target_modes": manifest["target_modes"]}

def validate_manifest(model: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    require(manifest.get("schema_version") == "topo_adapt_safe_mode_handoff_v0_1",
            "unsupported_mode_handoff_schema")
    m = validate_model(model)
    binding = manifest.get("model_binding", {})
    require(binding.get("schema_version") == "topo_adapt_kcrv_three_agent_multi_observation_v0_1",
            "model_binding_schema_mismatch")
    require(binding.get("model_sha256") == canonical_digest(model),
            "model_binding_digest_mismatch")
    projections = manifest.get("projection_catalog")
    modes = manifest.get("target_modes")
    require(isinstance(projections, dict) and projections, "projection_catalog_missing")
    require(isinstance(modes, dict) and modes, "target_modes_missing")
    for pid, item in projections.items():
        require(isinstance(pid, str) and pid and isinstance(item, dict), f"projection_entry_invalid:{pid}")
        actions = item.get("allowed_actions")
        require(isinstance(actions, list) and actions and len(actions) == len(set(actions)),
                f"projection_actions_invalid:{pid}")
        for agent in m["agents"]:
            require(set(actions) <= set(m["catalogs"][agent]), f"projection_action_not_supported:{pid}:{agent}")
        require(item.get("sha256") == projection_digest(manifest, pid), f"projection_digest_mismatch:{pid}")
    for mode_id, mode in modes.items():
        require(isinstance(mode, dict), f"target_mode_invalid:{mode_id}")
        state = mode.get("projection_by_agent")
        require(isinstance(state, dict) and set(state) == set(m["agents"]),
                f"target_mode_agent_set_mismatch:{mode_id}")
        require(all(pid in projections for pid in state.values()), f"target_mode_unknown_projection:{mode_id}")
    require(manifest.get("catalog_sha256") == canonical_digest(_catalog_payload(manifest)),
            "mode_catalog_digest_mismatch")
    return m

def verify_projection_state(model: dict[str, Any], manifest: dict[str, Any],
                            projection_by_agent: dict[str, str]) -> dict[str, Any]:
    """Check every joint action in the local-envelope Cartesian product."""
    m = validate_model(model)
    agents = m["agents"]
    require(isinstance(projection_by_agent, dict) and set(projection_by_agent) == set(agents),
            "projection_state_agent_set_mismatch")
    action_sets = {}
    for agent in agents:
        pid = projection_by_agent[agent]
        require(pid in manifest["projection_catalog"], f"unknown_projection:{agent}:{pid}")
        action_sets[agent] = manifest["projection_catalog"][pid]["allowed_actions"]
    vectors = list(itertools.product(*(action_sets[a] for a in agents)))
    receipts, counterexamples = [], []
    for vector in vectors:
        policy = {agent: {obs: vector[i] for obs in m["obs_classes"][agent]}
                  for i, agent in enumerate(agents)}
        report = verify_policy(model, {"policy_by_agent": policy})
        receipt = {"actions": dict(zip(agents, vector)),
                   "robust_viable": report["robust_viable"],
                   "policy_sha256": report["policy_sha256"],
                   "counterexample": report["counterexample"]}
        receipts.append(receipt)
        if not report["robust_viable"]:
            counterexamples.append(receipt)
    return {"robust_viable": not counterexamples,
            "allowed_joint_action_count": len(vectors),
            "safe_joint_action_count": len(vectors) - len(counterexamples),
            "counterexample_count": len(counterexamples),
            "counterexamples": counterexamples,
            "joint_action_receipts": receipts}

def _valid_ack(acks: dict[str, dict[str, Any]], generations: dict[str, int],
               projections: dict[str, str], manifest: dict[str, Any],
               agent: str, epoch: int) -> bool:
    ack = acks.get(agent)
    return isinstance(ack, dict) and ack.get("epoch") == epoch \
        and ack.get("generation") == generations[agent] \
        and ack.get("projection_sha256") == projection_digest(manifest, projections[agent])

def simulate_trace(model: dict[str, Any], manifest: dict[str, Any], trace: dict[str, Any],
                   max_events: int | None = None) -> dict[str, Any]:
    m = validate_manifest(model, manifest)
    agents = m["agents"]
    target_id = trace.get("target_mode_id")
    require(target_id in manifest["target_modes"], "unknown_target_mode")
    desired = manifest["target_modes"][target_id]["projection_by_agent"]
    if "initial_projection_by_agent" in trace:
        projections = dict(trace["initial_projection_by_agent"])
    else:
        initial_id = trace.get("initial_mode_id")
        require(initial_id in manifest["target_modes"], "unknown_initial_mode")
        projections = dict(manifest["target_modes"][initial_id]["projection_by_agent"])
    require(set(projections) == set(agents), "initial_projection_agent_set_mismatch")
    require(all(pid in manifest["projection_catalog"] for pid in projections.values()),
            "initial_projection_unknown")
    initial_safety = verify_projection_state(model, manifest, projections)
    if not initial_safety["robust_viable"]:
        return {"trace_id": trace.get("id"), "status": "UNSAFE_INITIAL_STATE",
                "target_reached": False, "fully_confirmed": False, "link_up": False,
                "projection_by_agent": projections, "generation_by_agent": {a: 0 for a in agents},
                "acknowledged_agents": [], "unsafe_transition_count": 0,
                "unsafe_attempt_count": 0, "final_state_robust_viable": False,
                "processed_event_count": 0, "rejection_reason": "initial_projection_state_not_robustly_viable",
                "transition_receipts": []}
    epoch = trace.get("epoch")
    initial_epoch = manifest.get("initial_epoch")
    require(isinstance(initial_epoch, int) and not isinstance(initial_epoch, bool) and initial_epoch >= 0,
            "initial_epoch_invalid")
    require(isinstance(epoch, int) and not isinstance(epoch, bool) and epoch > initial_epoch,
            "epoch_not_monotonic")
    generations = {a: 0 for a in agents}
    acks: dict[str, dict[str, Any]] = {}
    events = trace.get("events")
    require(isinstance(events, list), "trace_events_must_be_list")
    cap = len(events) if max_events is None else max_events
    require(isinstance(cap, int) and not isinstance(cap, bool) and cap >= 0, "event_cap_invalid")
    target_anchors = [a for a in agents if desired[a] == "HOLD_ONLY"]
    link_up, ack_lost = False, 0
    receipts, status, rejection = [], "COMPLETE", None
    processed = unsafe_transition_count = unsafe_attempt_count = 0

    for index, event in enumerate(events):
        if processed >= cap:
            status, rejection = "UNKNOWN_PROTOCOL", "event_cap_exceeded"
            break
        processed += 1
        if not isinstance(event, dict):
            status, rejection = "REJECTED_EVENT", f"event_not_object:{index}"
            break
        kind, agent = event.get("kind"), event.get("agent")
        if kind == "LINK_UP":
            link_up = True
        elif kind == "LINK_DOWN":
            link_up = False
        elif kind == "INSTALL":
            if agent not in agents:
                status, rejection = "REJECTED_EVENT", "unknown_install_agent"; break
            if not link_up:
                status, rejection = "REJECTED_EVENT", "install_requires_link_up"; break
            if event.get("epoch") != epoch:
                status, rejection = "REJECTED_EVENT", "stale_install_epoch"; break
            if event.get("generation") != generations[agent]:
                status, rejection = "REJECTED_EVENT", "stale_install_generation"; break
            pid = event.get("projection_id")
            if pid != desired[agent]:
                status, rejection = "REJECTED_EVENT", "install_not_in_target_mode"; break
            if event.get("projection_sha256") != projection_digest(manifest, pid):
                status, rejection = "REJECTED_EVENT", "install_projection_digest_mismatch"; break
            if pid == "ALLOW_REPAIR":
                if len(target_anchors) != 1:
                    status, rejection = "REJECTED_EVENT", "release_requires_single_target_anchor"; break
                anchor = target_anchors[0]
                if projections[anchor] != "HOLD_ONLY" or not _valid_ack(
                    acks, generations, projections, manifest, anchor, epoch):
                    status, rejection = "REJECTED_EVENT", "replacement_anchor_not_acknowledged"; break
            proposed = dict(projections); proposed[agent] = pid
            candidate_safety = verify_projection_state(model, manifest, proposed)
            if not candidate_safety["robust_viable"]:
                unsafe_attempt_count += 1
                status, rejection = "UNSAFE_TRANSITION", candidate_safety["counterexamples"][0]
                break
            changed = proposed[agent] != projections[agent]
            projections = proposed
            if changed:
                acks.pop(agent, None)
        elif kind in {"ACK_RECEIVED", "ACK_LOST"}:
            if agent not in agents:
                status, rejection = "REJECTED_EVENT", "unknown_ack_agent"; break
            if not link_up:
                status, rejection = "REJECTED_EVENT", "ack_requires_link_up"; break
            if event.get("epoch") != epoch:
                status, rejection = "REJECTED_EVENT", "stale_or_mismatched_ack_epoch"; break
            if event.get("generation") != generations[agent]:
                status, rejection = "REJECTED_EVENT", "stale_or_mismatched_ack_generation"; break
            if projections[agent] != desired[agent]:
                status, rejection = "REJECTED_EVENT", "ack_for_non_target_projection"; break
            expected = projection_digest(manifest, projections[agent])
            if event.get("projection_sha256") != expected:
                status, rejection = "REJECTED_EVENT", "stale_or_mismatched_projection_ack"; break
            if kind == "ACK_RECEIVED":
                acks[agent] = {"epoch": epoch, "generation": generations[agent],
                               "projection_sha256": expected}
            else:
                ack_lost += 1
        elif kind == "RESTART":
            if agent not in agents:
                status, rejection = "REJECTED_EVENT", "unknown_restart_agent"; break
            proposed = dict(projections); proposed[agent] = "HOLD_ONLY"
            candidate_safety = verify_projection_state(model, manifest, proposed)
            if not candidate_safety["robust_viable"]:
                unsafe_attempt_count += 1
                status, rejection = "UNSAFE_TRANSITION", candidate_safety["counterexamples"][0]
                break
            projections = proposed
            generations[agent] += 1
            acks.pop(agent, None)
        else:
            status, rejection = "UNKNOWN_PROTOCOL", f"unsupported_event_kind:{kind}"
            break

        safety = verify_projection_state(model, manifest, projections)
        if not safety["robust_viable"]:
            unsafe_transition_count += 1
            status, rejection = "UNSAFE_TRANSITION", safety["counterexamples"][0]
            break
        receipts.append({"event_index": index, "event_kind": kind, "link_up": link_up,
                         "projection_by_agent": dict(projections),
                         "generation_by_agent": dict(generations),
                         "acknowledged_agents": sorted(
                             a for a in agents if _valid_ack(acks, generations, projections, manifest, a, epoch)),
                         "robust_viable": True,
                         "allowed_joint_action_count": safety["allowed_joint_action_count"]})

    final_safety = verify_projection_state(model, manifest, projections)
    target_reached = projections == desired
    acknowledged = sorted(a for a in agents
                          if _valid_ack(acks, generations, projections, manifest, a, epoch))
    fully_confirmed = target_reached and set(acknowledged) == set(agents)
    if status == "COMPLETE" and not fully_confirmed:
        status = "SAFE_PARTIAL"
    return {"trace_id": trace.get("id"), "status": status, "link_up": link_up,
            "target_mode_id": target_id, "target_reached": target_reached,
            "fully_confirmed": fully_confirmed, "projection_by_agent": projections,
            "generation_by_agent": generations, "acknowledged_agents": acknowledged,
            "ack_lost_count": ack_lost, "processed_event_count": processed,
            "declared_event_count": len(events), "unsafe_transition_count": unsafe_transition_count,
            "unsafe_attempt_count": unsafe_attempt_count,
            "final_state_robust_viable": final_safety["robust_viable"],
            "allowed_joint_action_count": final_safety["allowed_joint_action_count"],
            "rejection_reason": rejection, "transition_receipts": receipts}

def build_handoff_events(manifest: dict[str, Any], initial_mode_id: str,
                         target_mode_id: str, epoch: int) -> list[dict[str, Any]]:
    """Construct a restrictive-first path between catalogue modes."""
    require(initial_mode_id in manifest["target_modes"], "unknown_initial_mode")
    require(target_mode_id in manifest["target_modes"], "unknown_target_mode")
    require(isinstance(epoch, int) and not isinstance(epoch, bool) and epoch > 0, "epoch_invalid")
    agents = list(manifest["target_modes"][initial_mode_id]["projection_by_agent"])
    current = dict(manifest["target_modes"][initial_mode_id]["projection_by_agent"])
    desired = manifest["target_modes"][target_mode_id]["projection_by_agent"]
    events: list[dict[str, Any]] = [{"kind": "LINK_UP"}]
    def install_and_ack(agent: str, pid: str) -> None:
        digest = projection_digest(manifest, pid)
        events.append({"kind": "INSTALL", "agent": agent, "projection_id": pid,
                       "projection_sha256": digest, "epoch": epoch, "generation": 0})
        current[agent] = pid
        events.append({"kind": "ACK_RECEIVED", "agent": agent, "projection_sha256": digest,
                       "epoch": epoch, "generation": 0})
    # Install all new target restrictions before any release.
    for agent in agents:
        if desired[agent] == "HOLD_ONLY" and current[agent] != "HOLD_ONLY":
            install_and_ack(agent, "HOLD_ONLY")
    # Attest every target anchor, including one already hold-only at source.
    for agent in agents:
        if desired[agent] == "HOLD_ONLY" and current[agent] == "HOLD_ONLY":
            if not any(e.get("kind") == "ACK_RECEIVED" and e.get("agent") == agent for e in events):
                events.append({"kind": "ACK_RECEIVED", "agent": agent,
                               "projection_sha256": projection_digest(manifest, "HOLD_ONLY"),
                               "epoch": epoch, "generation": 0})
    # Relaxations are accepted only after the target anchor has an exact ACK.
    for agent in agents:
        if desired[agent] == "ALLOW_REPAIR" and current[agent] != "ALLOW_REPAIR":
            install_and_ack(agent, "ALLOW_REPAIR")
    # Unchanged projections still attest the new epoch.
    for agent in agents:
        if not any(e.get("kind") == "ACK_RECEIVED" and e.get("agent") == agent for e in events):
            pid = current[agent]
            events.append({"kind": "ACK_RECEIVED", "agent": agent,
                           "projection_sha256": projection_digest(manifest, pid),
                           "epoch": epoch, "generation": 0})
    events.append({"kind": "LINK_DOWN"})
    return events

def verify_protocol(model: dict[str, Any], manifest: dict[str, Any],
                    max_events_per_trace: int | None = None) -> list[dict[str, Any]]:
    validate_manifest(model, manifest)
    traces = manifest.get("traces")
    require(isinstance(traces, list) and traces, "known_answer_traces_missing")
    reports = []
    for trace in traces:
        report = simulate_trace(model, manifest, trace, max_events_per_trace)
        for key, expected in trace.get("expected", {}).items():
            if report.get(key) != expected:
                raise ModeHandoffError(f"known_answer_mismatch:{trace.get('id')}:{key}:"
                                       f"got={report.get(key)!r}:expected={expected!r}")
        reports.append(report)
    return reports

def main() -> int:
    root = Path(__file__).resolve().parents[1]
    model = json.loads((root / "fixtures" / "kcrv_three_agent_multi_observation_v0_1.json").read_text())
    manifest = json.loads((root / "fixtures" / "safe_mode_handoff_v0_1.json").read_text())
    reports = verify_protocol(model, manifest)
    print(json.dumps(reports, indent=2, sort_keys=True))
    completed = sum(r["fully_confirmed"] for r in reports)
    safe = sum(r["final_state_robust_viable"] for r in reports)
    print(f"PASS: {len(reports)} traces; {completed} fully confirmed; {safe} safe final states")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
