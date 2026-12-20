#!/usr/bin/env python3
"""Co-design a minimum safe rectangular cover for bridge connectivity.

This bounded reference chooses an operational library that both covers every
robustly safe constant joint action and admits safe migration paths between all
selected modes. It is not a general temporal-contract synthesizer.
"""
from __future__ import annotations

import itertools
import json
from collections import deque
from pathlib import Path
from typing import Any

from verify_three_agent_kcrv import (
    canonical_digest,
    minimum_safe_rectangle_cover,
    validate_model,
)
from verify_safe_mode_lattice import (
    SafetyOracle,
    rectangle_key,
    verify_edge_handoff,
)


class LibraryCodesignError(ValueError):
    pass


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise LibraryCodesignError(reason)


def safe_constant_joint_relation(model: dict[str, Any], parsed: dict[str, Any]) -> set[tuple[str, ...]]:
    """Return the joint action vectors safe in every world and every outcome."""
    agents = parsed["agents"]
    safe: set[tuple[str, ...]] = set()
    for vector in itertools.product(*(parsed["catalogs"][a] for a in agents)):
        robust = True
        for world in parsed["worlds"]:
            outcomes = parsed["rowmap"][(world["id"], vector)]
            for outcome in outcomes:
                if (
                    not outcome["invariant_holds"]
                    or outcome["resource_debit_units"] > parsed["budget"]["initial_resource_units"]
                    or outcome["terminal_reserve_units"] < parsed["budget"]["minimum_terminal_reserve_units"]
                ):
                    robust = False
                    break
            if not robust:
                break
        if robust:
            safe.add(tuple(vector))
    return safe


def _cover_records(
    agents: list[str],
    covers: list[list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    records = []
    for cover in covers:
        modes = []
        for rectangle in cover:
            raw = rectangle["agent_action_sets"]
            mode = {agent: tuple(raw[agent]) for agent in agents}
            mode_id = rectangle_key(agents, mode)
            modes.append({
                "mode_id": mode_id,
                "action_sets": {agent: list(mode[agent]) for agent in agents},
                "rectangle": mode,
            })
        modes.sort(key=lambda item: item["mode_id"])
        digest = canonical_digest([item["mode_id"] for item in modes])
        records.append({"cover_digest": digest, "modes": modes})
    records.sort(key=lambda item: item["cover_digest"])
    return records


def _bridge_graph(
    oracle: SafetyOracle,
    modes: list[dict[str, Any]],
) -> tuple[dict[str, list[str]], dict[tuple[str, str], dict[str, Any]]]:
    agents = oracle.agents
    by_id = {item["mode_id"]: item for item in modes}
    adjacency = {mode_id: [] for mode_id in by_id}
    receipts: dict[tuple[str, str], dict[str, Any]] = {}
    mode_ids = sorted(by_id)
    for i, source_id in enumerate(mode_ids):
        source = {
            a: tuple(by_id[source_id]["rectangle"][a]) for a in agents
        }
        for target_id in mode_ids[i + 1:]:
            target = {
                a: tuple(by_id[target_id]["rectangle"][a]) for a in agents
            }
            report = verify_edge_handoff(oracle, source, target)
            if report["status"] != "SAFE_BRIDGE":
                continue
            reverse = verify_edge_handoff(oracle, target, source)
            require(reverse["status"] == "SAFE_BRIDGE", "asymmetric_bridge_graph")
            require(report["all_partial_states_safe"] and reverse["all_partial_states_safe"],
                    "unsafe_bridge_edge")
            adjacency[source_id].append(target_id)
            adjacency[target_id].append(source_id)
            receipts[(source_id, target_id)] = report
            receipts[(target_id, source_id)] = reverse
    for mode_id in adjacency:
        adjacency[mode_id].sort()
    return adjacency, receipts


def _components(adjacency: dict[str, list[str]]) -> list[list[str]]:
    seen: set[str] = set()
    components = []
    for start in sorted(adjacency):
        if start in seen:
            continue
        queue = deque([start])
        seen.add(start)
        component = []
        while queue:
            current = queue.popleft()
            component.append(current)
            for neighbor in adjacency[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
        components.append(sorted(component))
    return components


def _minimum_install_path(
    source_id: str,
    target_id: str,
    adjacency: dict[str, list[str]],
    edge_receipts: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any] | None:
    """Dijkstra: minimize projection installs, then hops, then mode-ID path."""
    best: dict[str, tuple[int, int, tuple[str, ...]]] = {
        source_id: (0, 0, (source_id,))
    }
    parent: dict[str, str | None] = {source_id: None}
    closed: set[str] = set()

    while True:
        current = None
        current_score = None
        for mode_id, score in best.items():
            if mode_id in closed:
                continue
            if current_score is None or score < current_score:
                current = mode_id
                current_score = score
        if current is None:
            return None
        if current == target_id:
            path = [current]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])  # type: ignore[arg-type]
            path.reverse()
            return {
                "mode_path": path,
                "total_projection_installs": best[current][0],
                "hop_count": best[current][1],
            }
        closed.add(current)
        for neighbor in adjacency[current]:
            receipt = edge_receipts[(current, neighbor)]
            edge_installs = (
                receipt["narrowing_install_count"] + receipt["expansion_install_count"]
            )
            previous = best[current]
            candidate = (
                previous[0] + edge_installs,
                previous[1] + 1,
                previous[2] + (neighbor,),
            )
            if neighbor not in best or candidate < best[neighbor]:
                best[neighbor] = candidate
                parent[neighbor] = current


def _analyze_cover(
    oracle: SafetyOracle,
    cover: dict[str, Any],
) -> dict[str, Any]:
    modes = cover["modes"]
    adjacency, receipts = _bridge_graph(oracle, modes)
    components = _components(adjacency)
    directed_edge_count = sum(len(items) for items in adjacency.values())
    undirected_edge_count = directed_edge_count // 2
    result = {
        "cover_digest": cover["cover_digest"],
        "mode_ids": [item["mode_id"] for item in modes],
        "modes": [
            {
                "mode_id": item["mode_id"],
                "action_sets": item["action_sets"],
            }
            for item in modes
        ],
        "mode_count": len(modes),
        "component_count": len(components),
        "components": components,
        "undirected_edge_count": undirected_edge_count,
        "directed_pair_count": len(modes) * (len(modes) - 1),
        "reachable_pair_count": 0,
        "unreachable_pair_count": 0,
        "route_hop_histogram": {},
        "total_directed_pair_projection_installs": None,
        "maximum_pair_projection_installs": None,
        "maximum_shortest_path_edges": None,
        "all_partial_states_safe": all(
            receipt["all_partial_states_safe"] for receipt in receipts.values()
        ),
        "pair_routes": [],
    }

    if len(components) != 1:
        result["unreachable_pair_count"] = sum(
            len(component) * (len(modes) - len(component))
            for component in components
        )
        # Count ordered unreachable pairs exactly (both directions).
        total_pairs = len(modes) * (len(modes) - 1)
        reachable_pairs = sum(len(component) * (len(component) - 1) for component in components)
        result["unreachable_pair_count"] = total_pairs - reachable_pairs
        return result

    total_installs = 0
    max_installs = 0
    max_hops = 0
    histogram: dict[str, int] = {}
    for source_id in sorted(adjacency):
        for target_id in sorted(adjacency):
            if source_id == target_id:
                continue
            route = _minimum_install_path(source_id, target_id, adjacency, receipts)
            require(route is not None, "connected_cover_has_unreachable_pair")
            edge_count = route["hop_count"]
            installs = route["total_projection_installs"]
            total_installs += installs
            max_installs = max(max_installs, installs)
            max_hops = max(max_hops, edge_count)
            histogram[str(edge_count)] = histogram.get(str(edge_count), 0) + 1

            # Retain a full auditable receipt for each chosen route.
            route_edges = []
            for left, right in zip(route["mode_path"], route["mode_path"][1:]):
                edge = receipts[(left, right)]
                require(edge["all_partial_states_safe"], "selected_route_has_unsafe_partial")
                route_edges.append({
                    "source_mode_id": left,
                    "target_mode_id": right,
                    "bridge_action_sets": edge["bridge_action_sets"],
                    "narrowing_install_count": edge["narrowing_install_count"],
                    "expansion_install_count": edge["expansion_install_count"],
                    "all_partial_states_safe": edge["all_partial_states_safe"],
                })
            result["pair_routes"].append({
                "source_mode_id": source_id,
                "target_mode_id": target_id,
                "mode_path": route["mode_path"],
                "hop_count": edge_count,
                "projection_install_count": installs,
                "edge_receipts": route_edges,
            })
    result.update({
        "reachable_pair_count": len(modes) * (len(modes) - 1),
        "unreachable_pair_count": 0,
        "route_hop_histogram": dict(sorted(histogram.items(), key=lambda item: int(item[0]))),
        "total_directed_pair_projection_installs": total_installs,
        "maximum_pair_projection_installs": max_installs,
        "maximum_shortest_path_edges": max_hops,
    })
    return result


def verify_mode_library_codesign(
    model: dict[str, Any],
    fixture: dict[str, Any],
    candidate_cap: int | None = None,
    optimal_cover_cap: int | None = None,
) -> dict[str, Any]:
    parsed = validate_model(model)
    require(fixture.get("schema_version") == "topo_adapt_mode_library_codesign_v0_1",
            "unsupported_library_codesign_schema")
    binding = fixture.get("model_binding", {})
    require(binding.get("schema_version") == model.get("schema_version"),
            "model_schema_binding_mismatch")
    model_sha = canonical_digest(model)
    require(binding.get("model_sha256") == model_sha, "model_binding_digest_mismatch")

    limits = fixture.get("limits", {})
    rectangle_cap = limits.get("max_rectangle_candidates", 10000)
    cover_cap = limits.get("max_optimal_covers", 10000)
    if candidate_cap is not None:
        rectangle_cap = min(rectangle_cap, candidate_cap)
    if optimal_cover_cap is not None:
        cover_cap = min(cover_cap, optimal_cover_cap)

    oracle = SafetyOracle(model)
    safe_joint = safe_constant_joint_relation(model, parsed)
    cover_report = minimum_safe_rectangle_cover(
        parsed["agents"], parsed["catalogs"], safe_joint,
        candidate_cap=rectangle_cap, optimal_cover_cap=cover_cap
    )
    if not cover_report.get("complete") or cover_report.get("status") != "COMPLETE":
        unknown_status = (
            "UNKNOWN_OPTIMAL_COVER_ENUMERATION"
            if cover_report.get("status") == "UNKNOWN_OPTIMAL_COVER"
            else "UNKNOWN_MINIMUM_COVER"
        )
        return {
            "search_status": unknown_status,
            "candidate_rectangle_count": cover_report.get("rectangle_candidate_upper_bound",
                                                          cover_report.get("rectangle_candidate_count")),
            "checked_rectangle_count": cover_report.get("rectangle_candidate_count"),
            "minimum_cover_size": cover_report.get("minimum_cover_count"),
            "optimal_cover_count": None,
            "selected_library": None,
        }

    cover_records = _cover_records(parsed["agents"], cover_report["covers"])
    analyses = [_analyze_cover(oracle, cover) for cover in cover_records]
    component_hist: dict[str, int] = {}
    edge_hist: dict[str, int] = {}
    diameter_hist: dict[str, int] = {}
    connected = []
    for analysis in analyses:
        component_hist[str(analysis["component_count"])] = (
            component_hist.get(str(analysis["component_count"]), 0) + 1
        )
        edge_hist[str(analysis["undirected_edge_count"])] = (
            edge_hist.get(str(analysis["undirected_edge_count"]), 0) + 1
        )
        if analysis["component_count"] == 1:
            connected.append(analysis)
            diameter = analysis["maximum_shortest_path_edges"]
            diameter_hist[str(diameter)] = diameter_hist.get(str(diameter), 0) + 1

    selected = None
    if connected:
        selected = min(
            connected,
            key=lambda item: (
                item["total_directed_pair_projection_installs"],
                item["maximum_shortest_path_edges"],
                item["undirected_edge_count"],
                item["cover_digest"],
            ),
        )

    result = {
        "search_status": "COMPLETE",
        "model_sha256": model_sha,
        "candidate_rectangle_count": cover_report["rectangle_candidate_count"],
        "safe_joint_action_count": cover_report["safe_joint_action_count"],
        "safe_rectangle_count": cover_report["safe_rectangle_count"],
        "minimum_cover_size": cover_report["minimum_cover_count"],
        "optimal_cover_count": cover_report["optimal_cover_count"],
        "connected_optimal_cover_count": len(connected),
        "disconnected_optimal_cover_count": len(analyses) - len(connected),
        "component_count_histogram": dict(sorted(component_hist.items(), key=lambda item: int(item[0]))),
        "direct_edge_count_histogram": dict(sorted(edge_hist.items(), key=lambda item: int(item[0]))),
        "connected_diameter_histogram": dict(sorted(diameter_hist.items(), key=lambda item: int(item[0]))),
        "best_cover_anchor_agents": sorted({
            agent
            for mode in (selected["modes"] if selected else [])
            for agent, actions in mode["action_sets"].items()
            if actions == ["hold"]
        }),
        "selected_library": selected,
        "oracle_cache_entry_count": len(oracle._cache),
    }

    expected = fixture.get("expected", {})
    for key, value in expected.items():
        if key == "best_cover_mode_count":
            actual = selected["mode_count"] if selected else None
        elif key == "best_cover_undirected_edge_count":
            actual = selected["undirected_edge_count"] if selected else None
        elif key == "best_cover_diameter":
            actual = selected["maximum_shortest_path_edges"] if selected else None
        elif key == "best_cover_directed_pair_count":
            actual = selected["reachable_pair_count"] if selected else None
        elif key == "best_cover_route_edge_histogram":
            actual = selected["route_hop_histogram"] if selected else None
        elif key == "best_cover_total_projection_installs":
            actual = selected["total_directed_pair_projection_installs"] if selected else None
        elif key == "best_cover_max_projection_installs_per_route":
            actual = selected["maximum_pair_projection_installs"] if selected else None
        elif key == "best_cover_all_partial_states_safe":
            actual = selected["all_partial_states_safe"] if selected else None
        elif key == "best_cover_anchor_agents":
            actual = result["best_cover_anchor_agents"]
        else:
            actual = result.get(key)
        require(actual == value,
                f"known_answer_mismatch:{key}:got={actual!r}:expected={value!r}")
    return result


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    model = json.loads((root / "fixtures" / "kcrv_three_agent_multi_observation_v0_1.json").read_text())
    fixture = json.loads((root / "fixtures" / "safe_mode_library_codesign_v0_1.json").read_text())
    report = verify_mode_library_codesign(model, fixture)
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["search_status"] != "COMPLETE":
        print("UNKNOWN: bounded library search did not finish")
        return 2
    selected = report["selected_library"]
    print(
        f"PASS: {report['minimum_cover_size']}-mode minimum cover; "
        f"{report['connected_optimal_cover_count']}/{report['optimal_cover_count']} connected; "
        f"selected install cost={selected['total_directed_pair_projection_installs'] if selected else 'none'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
