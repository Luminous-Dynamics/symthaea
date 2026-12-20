#!/usr/bin/env python3
"""Exhaustive verifier for a maximal common bridge between temporal contracts.

The bridge is the pointwise intersection of source and target local masks. If
that greatest common profile is safe under both contract automata, it is the
most permissive bridge in the pointwise-inclusion order. It can let an active
resource holder finish (exit) while preventing new entries when priorities
conflict. This remains a finite synthetic reference.
"""
from __future__ import annotations

import itertools
from collections import deque
import json
from pathlib import Path
from typing import Any

from verify_temporal_contract_switching import (
    ContractSwitchError,
    bridge_masks,
    canonical_digest,
    contract_by_id,
    map_target_state,
    mask_product_is_safe,
    masks_are_subset,
    masks_for_state,
    transition,
    validate_model,
)


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ContractSwitchError(reason)


def common_masks(source: dict[str, set[str]], target: dict[str, set[str]],
                 agents: list[str]) -> dict[str, set[str]]:
    return {agent: source[agent] & target[agent] for agent in agents}


def profile_permissions(profile: dict[str, set[str]]) -> int:
    return sum(len(actions) for actions in profile.values())


def state_pair_key(source: dict[str, Any], target: dict[str, Any]) -> tuple[Any, ...]:
    return (source["active"], source["cursor"], target["active"], target["cursor"])


def explore_common_bridge(
    agents: list[str], source_order: list[str], target_order: list[str],
    initial_pairs: list[tuple[dict[str, Any], dict[str, Any]]],
) -> dict[str, int]:
    """Explore every reachable paired automaton state and common joint action."""
    queue = deque((dict(s), dict(t)) for s, t in initial_pairs)
    seen: set[tuple[Any, ...]] = set()
    edges: set[tuple[Any, ...]] = set()
    profiles_checked = joint_profiles_checked = safe_joint_profiles = 0
    active_exit_edges = idle_enter_edges = 0
    aligned_idle_pairs = misaligned_idle_pairs = 0
    while queue:
        source_state, target_state = queue.popleft()
        key = state_pair_key(source_state, target_state)
        if key in seen:
            continue
        seen.add(key)
        source_masks = masks_for_state(agents, source_state)
        target_masks = masks_for_state(agents, target_state)
        profile = common_masks(source_masks, target_masks, agents)
        require(all(profile[a] for a in agents), "reachable_common_mask_empty")
        require(mask_product_is_safe(source_order, source_state, profile, agents),
                "reachable_profile_unsafe_under_source")
        require(mask_product_is_safe(target_order, target_state, profile, agents),
                "reachable_profile_unsafe_under_target")
        profiles_checked += 1

        if source_state["active"] is None:
            aligned = source_state["cursor"] == target_state["cursor"]
            if aligned:
                aligned_idle_pairs += 1
                require(sum("enter" in profile[a] for a in agents) == 1,
                        "aligned_idle_state_must_enable_one_entry")
            else:
                misaligned_idle_pairs += 1
                require(not any("enter" in profile[a] for a in agents),
                        "misaligned_idle_state_must_block_entry")
        else:
            require(source_state["active"] == target_state["active"],
                    "paired_automata_disagree_on_active_holder")

        vectors = itertools.product(*(sorted(profile[a]) for a in agents))
        for vector in vectors:
            joint = dict(zip(agents, vector))
            next_source, source_safe = transition(source_order, source_state, joint)
            next_target, target_safe = transition(target_order, target_state, joint)
            require(source_safe and target_safe, "common_action_unsafe_in_one_contract")
            safe_joint_profiles += 1
            next_key = state_pair_key(next_source, next_target)
            edge = (key, tuple(vector), next_key)
            edges.add(edge)
            if source_state["active"] is not None and joint[source_state["active"]] == "exit":
                active_exit_edges += 1
                require(next_source["active"] is None and next_target["active"] is None,
                        "common_exit_did_not_release_resource")
                require(next_source["cursor"] == next_target["cursor"],
                        "exit_successors_not_aligned")
            if source_state["active"] is None and "enter" in vector:
                idle_enter_edges += 1
                require(next_source["active"] == next_target["active"],
                        "common_entry_disagrees_on_holder")
            if next_key not in seen:
                queue.append((next_source, next_target))
            joint_profiles_checked += 1
    return {
        "reachable_state_pairs": len(seen),
        "common_profiles_checked": profiles_checked,
        "joint_action_profiles_checked": joint_profiles_checked,
        "safe_joint_action_profiles": safe_joint_profiles,
        "transition_edges": len(edges),
        "active_exit_edges": active_exit_edges,
        "idle_enter_edges": idle_enter_edges,
        "aligned_idle_state_pairs": aligned_idle_pairs,
        "misaligned_idle_state_pairs": misaligned_idle_pairs,
    }


def verify_maximal_common_bridge(
    model: dict[str, Any], fixture: dict[str, Any]
) -> dict[str, Any]:
    agents, contracts = validate_model(model)
    require(fixture.get("schema_version") ==
            "topo_adapt_maximal_common_bridge_v0_1", "unsupported_fixture_schema")
    model_sha = canonical_digest(model)
    require(fixture.get("model_binding", {}).get("model_sha256") == model_sha,
            "model_digest_mismatch")
    by_id = contract_by_id(contracts)
    pairs = [(a, b) for a in sorted(by_id) for b in sorted(by_id) if a != b]

    cases = 0
    source_safe = target_safe = common_safe = 0
    quiescent_permissions = common_permissions = 0
    extra_exit_cases = extra_exit_permissions = 0
    common_enter_cases = 0
    draining_exit_cases = 0
    paired_successors_checked = 0
    common_intermediate_profiles = 0
    unsafe_common_profiles = 0
    current_bridge_subsets = 0
    action_alphabet = set(model["actions"])
    reachable_state_pairs = joint_action_profiles_checked = safe_joint_action_profiles = 0
    transition_edges = active_exit_edges = idle_enter_edges = 0
    aligned_idle_state_pairs = misaligned_idle_state_pairs = 0

    for source_id, target_id in pairs:
        source_order = list(by_id[source_id]["priority_order"])
        target_order = list(by_id[target_id]["priority_order"])
        for source_state in [
            *({"active": None, "cursor": a} for a in agents),
            *({"active": a, "cursor": a} for a in agents),
        ]:
            target_state = map_target_state(source_order, target_order, source_state)
            s = masks_for_state(agents, source_state)
            t = masks_for_state(agents, target_state)
            q = bridge_masks(agents, source_state)
            c = common_masks(s, t, agents)
            cases += 1
            require(all(c[a] for a in agents), "empty_common_local_mask")
            require(all(c[a] <= s[a] and c[a] <= t[a] for a in agents),
                    "common_profile_not_subset_of_endpoints")
            require(all(c[a] <= action_alphabet for a in agents),
                    "common_profile_has_unknown_action")

            safe_s = mask_product_is_safe(source_order, source_state, s, agents)
            safe_t = mask_product_is_safe(target_order, target_state, t, agents)
            if safe_s:
                source_safe += 1
            if safe_t:
                target_safe += 1
            require(safe_s and safe_t, "endpoint_contract_unsafe")

            safe_common_s = mask_product_is_safe(source_order, source_state, c, agents)
            safe_common_t = mask_product_is_safe(target_order, target_state, c, agents)
            common_intermediate_profiles += 1
            if safe_common_s and safe_common_t:
                common_safe += 1
            else:
                unsafe_common_profiles += 1
                raise ContractSwitchError("common_intersection_not_safe_under_both")

            # Since c is exactly the pointwise intersection, every common
            # profile p must satisfy p_i subseteq c_i. If c itself is safe,
            # it is the greatest/maximally permissive common safe profile.
            current_bridge_subsets += int(masks_are_subset(q, c, agents))
            quiescent_permissions += profile_permissions(q)
            common_permissions += profile_permissions(c)
            if source_state["active"] is None:
                common_enter_cases += int(any("enter" in c[a] for a in agents))
            else:
                holder = source_state["active"]
                if "exit" in c[holder] and "exit" not in q[holder]:
                    extra_exit_cases += 1
                    extra_exit_permissions += 1
                    # Execute the draining exit under both automata and check
                    # that the resulting paired states are valid and safe.
                    joint = {a: ("exit" if a == holder else "wait") for a in agents}
                    next_s, safe_next_s = transition(source_order, source_state, joint)
                    next_t, safe_next_t = transition(target_order, target_state, joint)
                    require(safe_next_s and safe_next_t, "drain_exit_unsafe")
                    require(next_s["active"] is None and next_t["active"] is None,
                            "drain_exit_did_not_free_resource")
                    next_common = common_masks(
                        masks_for_state(agents, next_s),
                        masks_for_state(agents, next_t), agents
                    )
                    require(next_s["cursor"] == next_t["cursor"],
                            "drain_exit_failed_to_align_contract_states")
                    require(sum("enter" in mask for mask in next_common.values()) == 1,
                            "aligned_successor_does_not_enable_exactly_one_entry")
                    draining_exit_cases += 1
                    paired_successors_checked += 1

        initial_pairs = [
            (dict(state), map_target_state(source_order, target_order, state))
            for state in [
                *({"active": None, "cursor": a} for a in agents),
                *({"active": a, "cursor": a} for a in agents),
            ]
        ]
        graph = explore_common_bridge(agents, source_order, target_order, initial_pairs)
        reachable_state_pairs += graph["reachable_state_pairs"]
        joint_action_profiles_checked += graph["joint_action_profiles_checked"]
        safe_joint_action_profiles += graph["safe_joint_action_profiles"]
        transition_edges += graph["transition_edges"]
        active_exit_edges += graph["active_exit_edges"]
        idle_enter_edges += graph["idle_enter_edges"]
        aligned_idle_state_pairs += graph["aligned_idle_state_pairs"]
        misaligned_idle_state_pairs += graph["misaligned_idle_state_pairs"]

    result = {
        "search_status": "COMPLETE",
        "model_sha256": model_sha,
        "agent_count": len(agents),
        "contract_count": len(contracts),
        "directed_contract_transitions": len(pairs),
        "paired_contract_state_cases": cases,
        "source_safe_cases": source_safe,
        "target_safe_cases": target_safe,
        "common_intermediate_profiles_checked": common_intermediate_profiles,
        "common_profiles_safe_under_both": common_safe,
        "unsafe_common_profiles": unsafe_common_profiles,
        "quiescent_bridge_total_action_permissions": quiescent_permissions,
        "maximal_common_bridge_total_action_permissions": common_permissions,
        "additional_action_permissions": common_permissions - quiescent_permissions,
        "current_quiescent_bridge_is_subset_cases": current_bridge_subsets,
        "common_bridge_enter_enabled_cases": common_enter_cases,
        "additional_active_exit_cases": extra_exit_cases,
        "additional_active_exit_permissions": extra_exit_permissions,
        "safe_drain_exit_successors": draining_exit_cases,
        "aligned_free_successors_with_one_entry": paired_successors_checked,
        "paired_successor_states_checked": paired_successors_checked,
        "reachable_paired_automaton_states": reachable_state_pairs,
        "common_joint_action_profiles_checked": joint_action_profiles_checked,
        "safe_common_joint_action_profiles": safe_joint_action_profiles,
        "common_bridge_state_transition_edges": transition_edges,
        "active_holder_exit_edges": active_exit_edges,
        "common_bridge_new_entry_edges": idle_enter_edges,
        "aligned_idle_state_pairs": aligned_idle_state_pairs,
        "misaligned_idle_state_pairs": misaligned_idle_state_pairs,
    }
    for key, expected in fixture.get("expected", {}).items():
        require(result.get(key) == expected,
                f"known_answer_mismatch:{key}:got={result.get(key)!r}:expected={expected!r}")
    require(source_safe == target_safe == common_safe == cases,
            "incomplete_safety_coverage")
    require(extra_exit_cases == draining_exit_cases == paired_successors_checked,
            "incomplete_drain_exit_checks")
    require(joint_action_profiles_checked == safe_joint_action_profiles,
            "reachable_common_bridge_action_violation")
    return result


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    model = json.loads((root / "fixtures" / "temporal_contract_switching_v0_1.json").read_text())["model"]
    fixture = json.loads((root / "fixtures" / "maximal_common_bridge_v0_1.json").read_text())
    result = verify_maximal_common_bridge(model, fixture)
    print(json.dumps(result, indent=2, sort_keys=True))
    print(f"PASS: {result['paired_contract_state_cases']} paired states; "
          f"{result['unsafe_common_profiles']} unsafe common profiles; "
          f"{result['additional_active_exit_cases']} safe drain exits")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
