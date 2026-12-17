"""Read-only Mars worksite manifest and event-trace contract audit.

This module does not plan, schedule, dispatch, authorize or control robots.
It validates only identities and evidence-stage semantics in a synthetic
worksite fixture. It is not a simulation or a physical qualification tool.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping


def audit_manifest(manifest: Mapping[str, Any]) -> list[str]:
    """Return deterministic findings; an empty list means structural conformance only."""
    findings: set[str] = set()
    if not isinstance(manifest, Mapping):
        return ["manifest_not_object"]
    if manifest.get("schema_version") != "0.1.0":
        findings.add("unsupported_schema_version")
    if manifest.get("claim_ceiling") != "synthetic_worksite_manifest_and_trace_audit_only":
        findings.add("claim_ceiling_mismatch")

    scenario = manifest.get("scenario", {})
    if not isinstance(scenario, Mapping):
        findings.add("scenario_not_object")
    else:
        if scenario.get("evaluation_split") not in ("development", "validation", "held_out_test"):
            findings.add("evaluation_split_invalid")
        if not isinstance(scenario.get("source_lineage_id"), str) or not scenario.get("source_lineage_id", "").strip():
            findings.add("source_lineage_id_missing")
        if not isinstance(scenario.get("independent_unit_id"), str) or not scenario.get("independent_unit_id", "").strip():
            findings.add("independent_unit_id_missing")
        if scenario.get("evaluation_split") == "held_out_test" and scenario.get("policy_tuned_on_scenario") is True:
            findings.add("held_out_scenario_used_for_tuning")

    boundary = manifest.get("execution_boundary", {})
    if (
        not isinstance(boundary, Mapping)
        or boundary.get("mode") != "synthetic_only"
        or boundary.get("authority_state") != "not_applicable_synthetic"
        or boundary.get("physical_actuation_enabled") is not False
    ):
        findings.add("physical_authority_boundary_not_fail_closed")

    def index(items: Any, key: str, label: str) -> dict[str, Mapping[str, Any]]:
        if not isinstance(items, list):
            findings.add(f"{label}_not_array")
            return {}
        result: dict[str, Mapping[str, Any]] = {}
        for pos, item in enumerate(items):
            if not isinstance(item, Mapping):
                findings.add(f"{label}_{pos}_not_object")
                continue
            identifier = item.get(key)
            if not isinstance(identifier, str) or not identifier.strip():
                findings.add(f"{label}_{pos}_missing_identity")
                continue
            if identifier in result:
                findings.add(f"{label}_duplicate:{identifier}")
                continue
            result[identifier] = item
        return result

    platforms = index(manifest.get("platforms"), "platform_id", "platform")
    tools = index(manifest.get("tool_profiles"), "tool_profile_id", "tool")
    infrastructure = index(manifest.get("infrastructure"), "resource_id", "resource")
    tasks = index(manifest.get("tasks"), "task_id", "task")
    events = index(manifest.get("events"), "event_id", "event")
    observations = index(manifest.get("controller_visible_observations"), "observation_id", "observation")
    oracle = index(manifest.get("evaluator_only_truth"), "oracle_id", "oracle")

    # Capability and configuration applicability are exact, not inferred from role names.
    platform_capabilities: dict[str, set[str]] = {}
    for pid, platform in platforms.items():
        caps = platform.get("capabilities", [])
        if not isinstance(caps, list):
            findings.add(f"platform_capabilities_not_array:{pid}")
            platform_capabilities[pid] = set()
            continue
        ids: set[str] = set()
        for cap in caps:
            if not isinstance(cap, Mapping):
                findings.add(f"platform_capability_not_object:{pid}")
                continue
            profile_id = cap.get("profile_id")
            if not isinstance(profile_id, str) or not profile_id.strip():
                findings.add(f"platform_capability_missing_profile:{pid}")
                continue
            if profile_id in ids:
                findings.add(f"platform_capability_duplicate:{pid}:{profile_id}")
            ids.add(profile_id)
            state = cap.get("evidence_state")
            if state not in ("qualified", "synthetic_profile_only", "unavailable_or_unknown"):
                findings.add(f"platform_capability_invalid_state:{pid}:{profile_id}")
            evidence_ref = cap.get("evidence_ref")
            if state == "qualified" and (not isinstance(evidence_ref, str) or not evidence_ref.strip()):
                findings.add(f"qualified_capability_missing_evidence:{pid}:{profile_id}")
        platform_capabilities[pid] = ids

    for tid, tool in tools.items():
        host = tool.get("host_platform_id")
        if host not in platforms:
            findings.add(f"tool_host_platform_missing:{tid}")
        profile_ids = tool.get("capability_profile_ids", [])
        if not isinstance(profile_ids, list) or not all(isinstance(x, str) for x in profile_ids):
            findings.add(f"tool_capability_profiles_invalid:{tid}")

    # Validate task identity, assignment, resources, dependencies and acceptance chain.
    all_dependencies: dict[str, set[str]] = defaultdict(set)
    task_status = {}
    for tid, task in tasks.items():
        platform_id = task.get("assigned_platform_id")
        if platform_id not in platforms:
            findings.add(f"task_platform_missing:{tid}")
            continue
        required_capability = task.get("required_capability_profile_id")
        if required_capability not in platform_capabilities.get(platform_id, set()):
            findings.add(f"task_capability_not_on_platform:{tid}")
        tool_id = task.get("tool_profile_id")
        if tool_id is not None:
            tool = tools.get(tool_id)
            if tool is None:
                findings.add(f"task_tool_missing:{tid}")
            elif tool.get("host_platform_id") != platform_id:
                findings.add(f"task_tool_host_mismatch:{tid}")
            elif required_capability not in tool.get("capability_profile_ids", []):
                findings.add(f"task_tool_capability_mismatch:{tid}")

        depends_all = task.get("depends_on_all", [])
        depends_any = task.get("depends_on_any", [])
        if not isinstance(depends_all, list) or not isinstance(depends_any, list):
            findings.add(f"task_dependencies_invalid:{tid}")
            depends_all, depends_any = [], []
        for dep in depends_all:
            if dep == tid:
                findings.add(f"task_self_dependency:{tid}")
            elif dep not in tasks:
                findings.add(f"task_dependency_missing:{tid}:{dep}")
            all_dependencies[tid].add(dep)
        for group_index, group in enumerate(depends_any):
            if not isinstance(group, list) or not group:
                findings.add(f"task_any_group_invalid:{tid}:{group_index}")
                continue
            for dep in group:
                if dep == tid:
                    findings.add(f"task_self_dependency:{tid}")
                elif dep not in tasks:
                    findings.add(f"task_any_dependency_missing:{tid}:{dep}")
                all_dependencies[tid].add(dep)

        for claim in task.get("resource_claims", []):
            if not isinstance(claim, Mapping) or claim.get("resource_id") not in infrastructure:
                findings.add(f"task_resource_missing:{tid}")

        status = task.get("execution_status")
        task_status[tid] = status
        if task.get("authority_state") != "not_applicable_synthetic":
            findings.add(f"synthetic_task_authority_state_invalid:{tid}")
        if status == "independently_accepted":
            if not isinstance(task.get("accepted_output_ref"), str) or not task["accepted_output_ref"].strip():
                findings.add(f"accepted_task_missing_output:{tid}")
            if not isinstance(task.get("acceptance_evidence_ref"), str) or not task["acceptance_evidence_ref"].strip():
                findings.add(f"accepted_task_missing_evidence:{tid}")
            cap = next(
                (
                    c for c in platforms[platform_id].get("capabilities", [])
                    if isinstance(c, Mapping) and c.get("profile_id") == required_capability
                ),
                None,
            )
            if cap is None or cap.get("evidence_state") != "qualified":
                findings.add(f"accepted_task_capability_not_qualified:{tid}")
            if tool_id is not None:
                tool = tools.get(tool_id)
                if tool is None or tool.get("configuration_state") != "qualified" or tool.get("calibration_state") != "current":
                    findings.add(f"accepted_task_tool_not_current:{tid}")

    # Cycle detection over all-of and all possible any-of edges. This is stricter
    # than selecting one alternative, but it prevents cyclic candidate graphs.
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(node: str) -> None:
        if node in visiting:
            findings.add(f"task_dependency_cycle:{node}")
            return
        if node in visited:
            return
        visiting.add(node)
        for dep in sorted(all_dependencies.get(node, set())):
            if dep in tasks:
                visit(dep)
        visiting.remove(node)
        visited.add(node)

    for node in sorted(tasks):
        visit(node)

    # Event IDs and global sequence numbers are unique. Completion is not acceptance.
    sequences: set[int] = set()
    events_by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for event_id, event in events.items():
        sequence = event.get("sequence")
        if not isinstance(sequence, int) or isinstance(sequence, bool) or sequence < 0:
            findings.add(f"event_sequence_invalid:{event_id}")
        elif sequence in sequences:
            findings.add(f"event_sequence_duplicate:{sequence}")
        else:
            sequences.add(sequence)
        tid = event.get("task_id")
        if tid not in tasks:
            findings.add(f"event_task_missing:{event_id}")
        else:
            events_by_task[tid].append(event)

    for tid, task in tasks.items():
        task_events = sorted(events_by_task.get(tid, []), key=lambda x: x.get("sequence", -1))
        kinds = [event.get("kind") for event in task_events]
        if task.get("execution_status") == "independently_accepted":
            required_kinds = ("task_request", "independent_observation", "inspection_result", "independent_acceptance")
            for kind in required_kinds:
                if kind not in kinds:
                    findings.add(f"accepted_task_missing_event:{tid}:{kind}")
            request_events = [e for e in task_events if e.get("kind") == "task_request"]
            observation_events = [e for e in task_events if e.get("kind") == "independent_observation"]
            inspection_events = [e for e in task_events if e.get("kind") == "inspection_result"]
            accept_events = [e for e in task_events if e.get("kind") == "independent_acceptance"]
            expected_ref = task.get("acceptance_evidence_ref")
            matching_accepts = [e for e in accept_events if e.get("evidence_ref") == expected_ref]
            if not matching_accepts:
                findings.add(f"accepted_task_acceptance_receipt_mismatch:{tid}")
            if len(accept_events) != 1:
                findings.add(f"accepted_task_acceptance_event_count_invalid:{tid}")
            if request_events and observation_events and inspection_events and accept_events:
                ordered = [
                    request_events[0].get("sequence", -1),
                    observation_events[0].get("sequence", -1),
                    inspection_events[0].get("sequence", -1),
                    accept_events[0].get("sequence", -1),
                ]
                if ordered != sorted(ordered) or len(set(ordered)) != len(ordered):
                    findings.add(f"accepted_task_event_order_invalid:{tid}")
            for event in observation_events + inspection_events + accept_events:
                if not isinstance(event.get("evidence_ref"), str) or not event.get("evidence_ref", "").strip():
                    findings.add(f"accepted_task_stage_event_evidence_missing:{tid}")
            for event in matching_accepts:
                if event.get("actor_id") == task.get("assigned_platform_id"):
                    findings.add(f"acceptance_actor_is_assigned_platform:{tid}")
                if not isinstance(event.get("verifier_org_id"), str) or not event.get("verifier_org_id", "").strip():
                    findings.add(f"acceptance_verifier_missing:{tid}")
                if not isinstance(event.get("independence_attestation_ref"), str) or not event.get("independence_attestation_ref", "").strip():
                    findings.add(f"acceptance_independence_attestation_missing:{tid}")
        elif task.get("execution_status") == "robot_claimed_complete" and "independent_acceptance" not in kinds:
            # A robot completion claim remains a claim, not accepted output.
            if task.get("accepted_output_ref") is not None or task.get("acceptance_evidence_ref") is not None:
                findings.add(f"robot_claim_promoted_without_independent_acceptance:{tid}")

        # An accepted downstream task cannot depend on unaccepted mandatory parents.
        if task.get("execution_status") == "independently_accepted":
            for dep in task.get("depends_on_all", []):
                if dep in task_status and task_status[dep] != "independently_accepted":
                    findings.add(f"accepted_task_has_unaccepted_parent:{tid}:{dep}")
            for group in task.get("depends_on_any", []):
                if isinstance(group, list) and group and not any(task_status.get(dep) == "independently_accepted" for dep in group):
                    findings.add(f"accepted_task_has_unaccepted_alternative:{tid}")

    # Controller-visible observations and evaluator-only oracle are disjoint lists.
    observation_tasks = {obs.get("task_id") for obs in observations.values()}
    oracle_tasks = {truth.get("task_id") for truth in oracle.values()}
    for observation_id, observation in observations.items():
        if "evaluator_truth_ref" in observation:
            findings.add(f"evaluator_truth_leaked_to_controller_observation:{observation_id}")
    if not observation_tasks.issubset(tasks):
        findings.add("observation_task_missing")
    if not oracle_tasks.issubset(tasks):
        findings.add("oracle_task_missing")
    if set(observations).intersection(set(oracle)):
        findings.add("observation_oracle_identity_collision")

    # Validate fault targets without converting unknowns into safety passes.
    for fault in manifest.get("fault_schedule", []):
        if not isinstance(fault, Mapping):
            findings.add("fault_schedule_entry_invalid")
            continue
        target = fault.get("target_id")
        known = target in tasks or target in platforms or target in infrastructure or target in tools
        if not known:
            findings.add(f"fault_target_missing:{target}")

    return sorted(findings)
