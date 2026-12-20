#!/usr/bin/env python3
"""Finite intermittent-connectivity protocol checker for KCRV profiles.

Imports the parent rollout-closure and three-agent KCRV verifiers. No transport,
consensus, cryptography, wall-clock behavior, or physical operation is provided.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
from verify_three_agent_kcrv import verify_policy
from verify_profile_rollout import verify_rollout

class ProtocolError(ValueError):
    pass

def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ProtocolError(reason)

def _state_safety(model: dict[str,Any], rollout: dict[str,Any], installed: set[str]) -> dict[str,Any]:
    agents=model["agents"]
    candidate=rollout["candidate_profile"]["policy_by_agent"]
    fallback=rollout["fallback_profile"]["policy_by_agent"]
    mixed={a:(candidate[a] if a in installed else fallback[a]) for a in agents}
    return verify_policy(model,{"policy_by_agent":mixed})

def simulate_trace(model: dict[str,Any], rollout: dict[str,Any], trace: dict[str,Any], max_events: int|None=None) -> dict[str,Any]:
    agents=model["agents"]
    candidate_sha=rollout["candidate_profile"]["policy_sha256"]
    events=trace.get("events")
    require(isinstance(events,list),"trace_events_must_be_list")
    cap=len(events) if max_events is None else max_events
    require(isinstance(cap,int) and not isinstance(cap,bool) and cap>=0,"event_cap_invalid")
    link_up=False
    installed:set[str]=set()
    acknowledged:set[str]=set()
    ack_lost_count=0
    receipts=[]
    unsafe_transitions=0
    status="COMPLETE"
    rejection=None
    processed=0
    for index,event in enumerate(events):
        if processed>=cap:
            status="UNKNOWN_PROTOCOL"
            break
        processed+=1
        if not isinstance(event,dict):
            status="REJECTED_EVENT"; rejection=f"event_not_object:{index}"; break
        kind=event.get("kind")
        agent=event.get("agent")
        digest=event.get("profile_sha256")
        if kind=="LINK_UP":
            link_up=True
        elif kind=="LINK_DOWN":
            link_up=False
        elif kind=="INSTALL":
            if agent not in agents:
                status="REJECTED_EVENT"; rejection="unknown_install_agent"; break
            if not link_up:
                status="REJECTED_EVENT"; rejection="install_requires_link_up"; break
            if digest!=candidate_sha:
                status="REJECTED_EVENT"; rejection="candidate_profile_digest_mismatch"; break
            if agent not in installed:
                installed.add(agent)
                acknowledged.discard(agent)
            # Repeating INSTALL for the same profile is idempotent: preserve a
            # valid ACK already received for this exact digest.
        elif kind in {"ACK_RECEIVED","ACK_LOST"}:
            if agent not in agents:
                status="REJECTED_EVENT"; rejection="unknown_ack_agent"; break
            if agent not in installed:
                status="REJECTED_EVENT"; rejection="ack_for_not_installed_agent"; break
            if digest!=candidate_sha:
                status="REJECTED_EVENT"; rejection="stale_or_mismatched_profile_ack"; break
            if kind=="ACK_RECEIVED":
                acknowledged.add(agent)
            else:
                ack_lost_count+=1
        elif kind=="RESTART":
            if agent not in agents:
                status="REJECTED_EVENT"; rejection="unknown_restart_agent"; break
            installed.discard(agent)
            acknowledged.discard(agent)
        else:
            status="UNKNOWN_PROTOCOL"
            rejection=f"unsupported_event_kind:{kind}"
            break

        # Re-check the exact mixed policy after every state transition.
        policy_result=_state_safety(model,rollout,installed)
        safe=policy_result["robust_viable"]
        if not safe:
            unsafe_transitions+=1
            status="UNSAFE_TRANSITION"
            rejection=policy_result["counterexample"]
            break
        receipts.append({
            "event_index":index,
            "event_kind":kind,
            "link_up":link_up,
            "installed_agents":sorted(installed),
            "acknowledged_agents":sorted(acknowledged),
            "mixed_policy_sha256":policy_result["policy_sha256"],
            "robust_viable":safe,
            "minimum_progress_units":policy_result["minimum_progress_units"],
        })
    fully_confirmed=(installed==set(agents) and acknowledged==set(agents))
    final_policy=_state_safety(model,rollout,installed)
    return {
        "trace_id":trace.get("id"),
        "status":status,
        "link_up":link_up,
        "installed_agents":sorted(installed),
        "acknowledged_agents":sorted(acknowledged),
        "fully_confirmed":fully_confirmed,
        "ack_lost_count":ack_lost_count,
        "processed_event_count":processed,
        "declared_event_count":len(events),
        "unsafe_transition_count":unsafe_transitions,
        "final_mixed_policy_sha256":final_policy["policy_sha256"],
        "minimum_progress_units":final_policy["minimum_progress_units"],
        "final_state_robust_viable":final_policy["robust_viable"],
        "rejection_reason":rejection,
        "transition_receipts":receipts,
    }

def verify_protocol(model: dict[str,Any], rollout: dict[str,Any], manifest: dict[str,Any], max_events_per_trace: int|None=None) -> list[dict[str,Any]]:
    require(manifest.get("schema_version")=="topo_adapt_interrupted_coordination_protocol_v0_1","unsupported_protocol_schema")
    # No protocol event is simulated unless every installation subset has already
    # been proven safe by the independent rollout-closure oracle.
    rollout_report=verify_rollout(model,rollout)
    require(rollout_report["rollout_closed"] is True,"candidate_profile_not_rollout_closed")
    require(manifest.get("candidate_sha256")==rollout["candidate_profile"]["policy_sha256"],"manifest_candidate_digest_mismatch")
    require(manifest.get("fallback_sha256")==rollout["fallback_profile"]["policy_sha256"],"manifest_fallback_digest_mismatch")
    traces=manifest.get("traces")
    require(isinstance(traces,list) and traces,"protocol_traces_missing")
    results=[]
    for trace in traces:
        result=simulate_trace(model,rollout,trace,max_events_per_trace)
        for key,expected in trace.get("expected",{}).items():
            if result.get(key)!=expected:
                raise ProtocolError(f"known_answer_mismatch:{trace.get('id')}:{key}:got={result.get(key)!r}:expected={expected!r}")
        results.append(result)
    return results

def main():
    root=Path(__file__).resolve().parents[1]
    model=json.loads((root/"fixtures"/"kcrv_three_agent_multi_observation_v0_1.json").read_text())
    rollout=json.loads((root/"fixtures"/"profile_rollout_known_answers_v0_1.json").read_text())
    manifest=json.loads((root/"fixtures"/"intermittent_coordination_protocol_v0_1.json").read_text())
    results=verify_protocol(model,rollout,manifest)
    print(json.dumps(results,indent=2,sort_keys=True))
    print(f"PASS: {len(results)} protocol traces; every transition remains rollout-safe")
    return 0
if __name__=="__main__": raise SystemExit(main())
