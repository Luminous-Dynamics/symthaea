#!/usr/bin/env python3
"""Enumerate robustly safe rectangular modes and compile safe bridge routes.

This is a finite action-envelope reference, not a runtime controller.
"""
from __future__ import annotations

import itertools
import json
from collections import deque
from pathlib import Path
from typing import Any

from verify_three_agent_kcrv import canonical_digest, validate_model, verify_policy


class ModeLatticeError(ValueError):
    pass


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ModeLatticeError(reason)


def rectangle_key(agents: list[str], rectangle: dict[str, tuple[str, ...]]) -> str:
    return canonical_digest({agent: list(rectangle[agent]) for agent in agents})


def nonempty_subsets(actions: list[str]) -> list[tuple[str, ...]]:
    return [
        subset
        for size in range(1, len(actions) + 1)
        for subset in itertools.combinations(actions, size)
    ]


class SafetyOracle:
    """Memoized universal safety checks over local action-envelope rectangles."""

    def __init__(self, model: dict[str, Any]):
        self.parsed = validate_model(model)
        self.model = model
        self.agents = list(self.parsed["agents"])
        self.obs_classes = self.parsed["obs_classes"]
        self.actions = self.parsed["catalogs"]
        self._cache: dict[tuple[tuple[str, ...], ...], dict[str, Any]] = {}

    def check(self, rectangle: dict[str, tuple[str, ...]]) -> dict[str, Any]:
        require(set(rectangle) == set(self.agents), "rectangle_agent_set_mismatch")
        normalized = tuple(tuple(rectangle[a]) for a in self.agents)
        if normalized in self._cache:
            return self._cache[normalized]

        for agent, allowed in zip(self.agents, normalized):
            require(bool(allowed), f"empty_local_action_set:{agent}")
            require(len(allowed) == len(set(allowed)), f"duplicate_local_action:{agent}")
            require(set(allowed) <= set(self.actions[agent]), f"unsupported_local_action:{agent}")

        vectors = list(itertools.product(*normalized))
        unsafe = []
        minimum_progress = None
        for vector in vectors:
            policy = {
                agent: {obs: vector[index] for obs in self.obs_classes[agent]}
                for index, agent in enumerate(self.agents)
            }
            report = verify_policy(self.model, {"policy_by_agent": policy})
            progress = report.get("minimum_progress_units")
            if progress is not None:
                minimum_progress = progress if minimum_progress is None else min(minimum_progress, progress)
            if not report["robust_viable"]:
                unsafe.append({
                    "joint_action": dict(zip(self.agents, vector)),
                    "counterexample": report.get("counterexample"),
                })

        result = {
            "robust_viable": not unsafe,
            "joint_action_count": len(vectors),
            "safe_joint_action_count": len(vectors) - len(unsafe),
            "unsafe_joint_action_count": len(unsafe),
            "unsafe_counterexamples": unsafe,
            "minimum_progress_units": minimum_progress,
            "rectangle_sha256": rectangle_key(self.agents, dict(zip(self.agents, normalized))),
        }
        self._cache[normalized] = result
        return result


def enumerate_safe_modes(
    model: dict[str, Any],
    candidate_cap: int = 10000,
) -> dict[str, Any]:
    parsed = validate_model(model)
    agents = list(parsed["agents"])
    catalogs = parsed["catalogs"]
    require(isinstance(candidate_cap, int) and not isinstance(candidate_cap, bool) and candidate_cap > 0,
            "candidate_cap_invalid")
    candidate_count = 1
    for agent in agents:
        candidate_count *= (1 << len(catalogs[agent])) - 1
    if candidate_count > candidate_cap:
        return {
            "search_status": "UNKNOWN_MODE_ENUMERATION",
            "candidate_rectangle_count": candidate_count,
            "checked_candidate_count": 0,
            "safe_modes": [],
            "unsafe_rectangle_count": None,
            "cache_entry_count": 0,
        }

    # Materialize subsets only after the bound proves enumeration is tractable.
    subsets = {agent: nonempty_subsets(catalogs[agent]) for agent in agents}
    oracle = SafetyOracle(model)
    safe_modes = []
    unsafe_count = 0
    for action_sets in itertools.product(*(subsets[a] for a in agents)):
        rectangle = {agent: tuple(action_sets[i]) for i, agent in enumerate(agents)}
        report = oracle.check(rectangle)
        if report["robust_viable"]:
            mode_id = rectangle_key(agents, rectangle)
            safe_modes.append({
                "mode_id": mode_id,
                "action_sets": {agent: list(rectangle[agent]) for agent in agents},
                "joint_action_count": report["joint_action_count"],
                "minimum_progress_units": report["minimum_progress_units"],
            })
        else:
            unsafe_count += 1

    safe_modes.sort(key=lambda item: item["mode_id"])
    return {
        "search_status": "COMPLETE",
        "candidate_rectangle_count": candidate_count,
        "checked_candidate_count": candidate_count,
        "safe_modes": safe_modes,
        "unsafe_rectangle_count": unsafe_count,
        "cache_entry_count": len(oracle._cache),
    }


def intersection_bridge(
    agents: list[str],
    source: dict[str, tuple[str, ...]],
    target: dict[str, tuple[str, ...]],
) -> tuple[dict[str, tuple[str, ...]] | None, list[str]]:
    bridge: dict[str, tuple[str, ...]] = {}
    empty_coordinates = []
    for agent in agents:
        overlap = tuple(action for action in source[agent] if action in set(target[agent]))
        if not overlap:
            empty_coordinates.append(agent)
        else:
            bridge[agent] = overlap
    if empty_coordinates:
        return None, empty_coordinates
    return bridge, []


def shortest_mode_path(
    modes_by_id: dict[str, dict[str, Any]],
    source_id: str,
    target_id: str,
    agents: list[str],
) -> list[str] | None:
    require(source_id in modes_by_id, "unknown_source_mode")
    require(target_id in modes_by_id, "unknown_target_mode")
    if source_id == target_id:
        return [source_id]

    queue = deque([source_id])
    parent: dict[str, str | None] = {source_id: None}

    while queue:
        current_id = queue.popleft()
        current = {
            a: tuple(modes_by_id[current_id]["action_sets"][a]) for a in agents
        }
        for neighbor_id in sorted(modes_by_id):
            if neighbor_id in parent or neighbor_id == current_id:
                continue
            neighbor = {
                a: tuple(modes_by_id[neighbor_id]["action_sets"][a]) for a in agents
            }
            bridge, empty = intersection_bridge(agents, current, neighbor)
            if bridge is None or empty:
                continue
            parent[neighbor_id] = current_id
            if neighbor_id == target_id:
                path = [target_id]
                while parent[path[-1]] is not None:
                    path.append(parent[path[-1]])  # type: ignore[arg-type]
                return list(reversed(path))
            queue.append(neighbor_id)
    return None


def verify_edge_handoff(
    oracle: SafetyOracle,
    source: dict[str, tuple[str, ...]],
    target: dict[str, tuple[str, ...]],
) -> dict[str, Any]:
    agents = oracle.agents
    bridge, empty_coordinates = intersection_bridge(agents, source, target)
    if bridge is None:
        return {
            "status": "NO_DIRECT_BRIDGE",
            "empty_intersection_agents": empty_coordinates,
            "all_partial_states_safe": None,
            "narrowing_receipts": [],
            "expansion_receipts": [],
        }

    narrowing = []
    current = {a: tuple(source[a]) for a in agents}
    for agent in agents:
        next_actions = tuple(bridge[agent])
        if current[agent] == next_actions:
            continue
        require(set(next_actions) <= set(current[agent]), "narrowing_not_subset_of_source")
        current[agent] = next_actions
        receipt = oracle.check(current)
        narrowing.append({
            "agent": agent,
            "action_sets": {a: list(current[a]) for a in agents},
            "robust_viable": receipt["robust_viable"],
            "rectangle_sha256": receipt["rectangle_sha256"],
        })
        require(receipt["robust_viable"], "unsafe_partial_narrowing_state")

    bridge_receipt = oracle.check(current)
    require(bridge_receipt["robust_viable"], "intersection_bridge_not_safe")

    expansion = []
    for agent in agents:
        next_actions = tuple(target[agent])
        if current[agent] == next_actions:
            continue
        require(set(current[agent]) <= set(next_actions), "expansion_not_subset_of_target")
        current[agent] = next_actions
        receipt = oracle.check(current)
        expansion.append({
            "agent": agent,
            "action_sets": {a: list(current[a]) for a in agents},
            "robust_viable": receipt["robust_viable"],
            "rectangle_sha256": receipt["rectangle_sha256"],
        })
        require(receipt["robust_viable"], "unsafe_partial_expansion_state")

    final_receipt = oracle.check(current)
    require(final_receipt["robust_viable"], "target_mode_not_safe")
    return {
        "status": "SAFE_BRIDGE",
        "bridge_action_sets": {a: list(bridge[a]) for a in agents},
        "all_partial_states_safe": all(
            row["robust_viable"] for row in narrowing + expansion
        ) and bridge_receipt["robust_viable"] and final_receipt["robust_viable"],
        "narrowing_install_count": len(narrowing),
        "expansion_install_count": len(expansion),
        "narrowing_receipts": narrowing,
        "bridge_receipt": {
            "robust_viable": bridge_receipt["robust_viable"],
            "rectangle_sha256": bridge_receipt["rectangle_sha256"],
        },
        "expansion_receipts": expansion,
        "target_receipt": {
            "robust_viable": final_receipt["robust_viable"],
            "rectangle_sha256": final_receipt["rectangle_sha256"],
        },
    }


def compile_transition(
    oracle: SafetyOracle,
    modes: list[dict[str, Any]],
    source_id: str,
    target_id: str,
) -> dict[str, Any]:
    modes_by_id = {item["mode_id"]: item for item in modes}
    path = shortest_mode_path(modes_by_id, source_id, target_id, oracle.agents)
    if path is None:
        return {
            "status": "NO_SAFE_ROUTE",
            "source_mode_id": source_id,
            "target_mode_id": target_id,
            "mode_path": [],
            "edge_receipts": [],
            "all_partial_states_safe": None,
        }

    edge_receipts = []
    for source_mode_id, target_mode_id in zip(path, path[1:]):
        source = {
            a: tuple(modes_by_id[source_mode_id]["action_sets"][a])
            for a in oracle.agents
        }
        target = {
            a: tuple(modes_by_id[target_mode_id]["action_sets"][a])
            for a in oracle.agents
        }
        receipt = verify_edge_handoff(oracle, source, target)
        require(receipt["status"] == "SAFE_BRIDGE", "path_edge_missing_safe_bridge")
        edge_receipts.append({
            "source_mode_id": source_mode_id,
            "target_mode_id": target_mode_id,
            **receipt,
        })

    return {
        "status": "SAFE_ROUTE",
        "source_mode_id": source_id,
        "target_mode_id": target_id,
        "mode_path": path,
        "edge_count": max(0, len(path) - 1),
        "edge_receipts": edge_receipts,
        "all_partial_states_safe": all(
            edge["all_partial_states_safe"] for edge in edge_receipts
        ),
        "total_narrowing_installs": sum(
            edge["narrowing_install_count"] for edge in edge_receipts
        ),
        "total_expansion_installs": sum(
            edge["expansion_install_count"] for edge in edge_receipts
        ),
    }


def verify_mode_lattice(
    model: dict[str, Any],
    fixture: dict[str, Any],
    candidate_cap: int | None = None,
    pair_cap: int | None = None,
) -> dict[str, Any]:
    parsed = validate_model(model)
    require(fixture.get("schema_version") == "topo_adapt_safe_mode_lattice_v0_1",
            "unsupported_mode_lattice_schema")
    binding = fixture.get("model_binding", {})
    require(binding.get("schema_version") == model.get("schema_version"),
            "model_schema_binding_mismatch")
    require(binding.get("model_sha256") == canonical_digest(model),
            "model_binding_digest_mismatch")

    enumeration = fixture.get("enumeration", {})
    mode_limit = enumeration.get("max_candidate_rectangles", 10000)
    pair_limit = enumeration.get("max_directed_pairs", 50000)
    if candidate_cap is not None:
        mode_limit = min(mode_limit, candidate_cap)

    enumeration_result = enumerate_safe_modes(model, mode_limit)
    if enumeration_result["search_status"] != "COMPLETE":
        return {
            "search_status": "UNKNOWN_MODE_ENUMERATION",
            "candidate_rectangle_count": enumeration_result["candidate_rectangle_count"],
            "checked_candidate_count": enumeration_result["checked_candidate_count"],
            "safe_mode_count": None,
            "pair_search_status": "NOT_STARTED",
        }

    modes = enumeration_result["safe_modes"]
    mode_count = len(modes)
    directed_pair_count = mode_count * (mode_count - 1)
    if pair_cap is not None:
        pair_limit = min(pair_limit, pair_cap)
    require(isinstance(pair_limit, int) and not isinstance(pair_limit, bool) and pair_limit > 0,
            "pair_cap_invalid")
    if directed_pair_count > pair_limit:
        return {
            "search_status": "UNKNOWN_PAIR_ENUMERATION",
            "candidate_rectangle_count": enumeration_result["candidate_rectangle_count"],
            "checked_candidate_count": enumeration_result["checked_candidate_count"],
            "safe_mode_count": mode_count,
            "directed_pair_count": directed_pair_count,
            "checked_pair_count": 0,
            "disconnected_pair_count": None,
        }

    oracle = SafetyOracle(model)
    modes_by_id = {item["mode_id"]: item for item in modes}
    histogram: dict[str, int] = {}
    direct_bridge_pairs = no_direct_bridge_pairs = reachable_pairs = disconnected_pairs = 0
    maximum_distance = 0
    all_partial_states_safe = True
    total_edges_across_routes = 0
    total_narrowing_installs = 0
    total_expansion_installs = 0
    route_install_histogram: dict[str, int] = {}
    pair_receipt_digest_inputs = []

    for source_id in sorted(modes_by_id):
        for target_id in sorted(modes_by_id):
            if source_id == target_id:
                continue
            source = {
                a: tuple(modes_by_id[source_id]["action_sets"][a]) for a in parsed["agents"]
            }
            target = {
                a: tuple(modes_by_id[target_id]["action_sets"][a]) for a in parsed["agents"]
            }
            direct_bridge, empty = intersection_bridge(parsed["agents"], source, target)
            if direct_bridge is None:
                no_direct_bridge_pairs += 1
            else:
                direct_bridge_pairs += 1

            route = compile_transition(oracle, modes, source_id, target_id)
            if route["status"] != "SAFE_ROUTE":
                disconnected_pairs += 1
                continue
            reachable_pairs += 1
            distance = route["edge_count"]
            maximum_distance = max(maximum_distance, distance)
            histogram[str(distance)] = histogram.get(str(distance), 0) + 1
            all_partial_states_safe = all_partial_states_safe and route["all_partial_states_safe"]
            total_edges_across_routes += distance
            total_narrowing_installs += route["total_narrowing_installs"]
            total_expansion_installs += route["total_expansion_installs"]
            route_installs = route["total_narrowing_installs"] + route["total_expansion_installs"]
            route_install_histogram[str(route_installs)] = route_install_histogram.get(str(route_installs), 0) + 1
            pair_receipt_digest_inputs.append({
                "source_mode_id": source_id,
                "target_mode_id": target_id,
                "mode_path": route["mode_path"],
                "edge_count": distance,
                "all_partial_states_safe": route["all_partial_states_safe"],
                "total_narrowing_installs": route["total_narrowing_installs"],
                "total_expansion_installs": route["total_expansion_installs"],
            })

    result = {
        "search_status": "COMPLETE",
        "candidate_rectangle_count": enumeration_result["candidate_rectangle_count"],
        "checked_candidate_count": enumeration_result["checked_candidate_count"],
        "safe_mode_count": mode_count,
        "unsafe_rectangle_count": enumeration_result["unsafe_rectangle_count"],
        "directed_pair_count": directed_pair_count,
        "checked_pair_count": directed_pair_count,
        "direct_bridge_pair_count": direct_bridge_pairs,
        "no_direct_bridge_pair_count": no_direct_bridge_pairs,
        "reachable_pair_count": reachable_pairs,
        "disconnected_pair_count": disconnected_pairs,
        "maximum_shortest_path_edges": maximum_distance,
        "path_length_histogram": dict(sorted(histogram.items(), key=lambda item: int(item[0]))),
        "total_edges_across_routes": total_edges_across_routes,
        "total_narrowing_installs": total_narrowing_installs,
        "total_expansion_installs": total_expansion_installs,
        "total_projection_installs": total_narrowing_installs + total_expansion_installs,
        "maximum_projection_installs_per_route": max((int(k) for k in route_install_histogram), default=0),
        "route_projection_install_histogram": dict(sorted(
            route_install_histogram.items(), key=lambda item: int(item[0]))),
        "all_transition_partials_safe": all_partial_states_safe,
        "pair_receipts_sha256": canonical_digest(pair_receipt_digest_inputs),
        "oracle_cache_entry_count": len(oracle._cache),
    }

    selected = fixture.get("selected_transition")
    if selected is not None:
        source_sets = selected.get("source_action_sets")
        target_sets = selected.get("target_action_sets")
        require(isinstance(source_sets, dict) and set(source_sets) == set(parsed["agents"]),
                "selected_transition_source_agent_set_mismatch")
        require(isinstance(target_sets, dict) and set(target_sets) == set(parsed["agents"]),
                "selected_transition_target_agent_set_mismatch")
        source = {a: tuple(source_sets[a]) for a in parsed["agents"]}
        target = {a: tuple(target_sets[a]) for a in parsed["agents"]}
        source_id = rectangle_key(parsed["agents"], source)
        target_id = rectangle_key(parsed["agents"], target)
        require(source_id in modes_by_id and target_id in modes_by_id,
                "selected_transition_endpoint_not_safe_mode")
        direct, empty = intersection_bridge(parsed["agents"], source, target)
        route = compile_transition(oracle, modes, source_id, target_id)
        require(route["status"] == "SAFE_ROUTE", "selected_transition_has_no_safe_route")
        expected_edges = selected.get("expected_shortest_path_edges")
        require(route["edge_count"] == expected_edges,
                f"selected_transition_distance_mismatch:got={route['edge_count']}:expected={expected_edges}")
        require(route["all_partial_states_safe"], "selected_transition_has_unsafe_partial_state")
        result["selected_transition"] = {
            "source_mode_id": source_id,
            "target_mode_id": target_id,
            "direct_bridge_available": direct is not None,
            "empty_intersection_agents": empty,
            "mode_path": route["mode_path"],
            "shortest_path_edges": route["edge_count"],
            "all_partial_states_safe": route["all_partial_states_safe"],
        }

    for key, expected in fixture.get("expected", {}).items():
        require(result.get(key) == expected,
                f"known_answer_mismatch:{key}:got={result.get(key)!r}:expected={expected!r}")
    return result


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    model = json.loads((root / "fixtures" / "kcrv_three_agent_multi_observation_v0_1.json").read_text())
    fixture = json.loads((root / "fixtures" / "safe_mode_lattice_v0_1.json").read_text())
    report = verify_mode_lattice(model, fixture)
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["search_status"] != "COMPLETE":
        print("UNKNOWN: search cap prevented a complete result")
        return 2
    print(
        f"PASS: {report['safe_mode_count']} safe modes; "
        f"{report['reachable_pair_count']}/{report['directed_pair_count']} routes; "
        f"diameter={report['maximum_shortest_path_edges']}; "
        f"all_partial_states_safe={report['all_transition_partials_safe']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
