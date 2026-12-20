#!/usr/bin/env python3
"""Exercise the migration protocol over the selected connected minimum cover.

The selected cover must retain complete safe constant-joint-action coverage.
This reference then checks every selected mode-pair route, every event prefix,
single-ACK loss, and restart at every reachable nonterminal prefix/participant.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

from verify_three_agent_kcrv import canonical_digest, validate_model
from verify_safe_mode_lattice import SafetyOracle
from verify_safe_mode_library_codesign import (
    LibraryCodesignError,
    verify_mode_library_codesign,
)
from verify_lattice_reconfiguration import (
    MigrationEngine,
    Route,
    build_events,
    resume_events,
)
from verify_safe_mode_lattice import verify_mode_lattice


class SelectedLibraryMigrationError(ValueError):
    pass


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise SelectedLibraryMigrationError(reason)


def verify_selected_library_migration(
    model: dict[str, Any],
    library_fixture: dict[str, Any],
    lattice_fixture: dict[str, Any],
    protocol_fixture: dict[str, Any],
) -> dict[str, Any]:
    parsed = validate_model(model)
    require(protocol_fixture.get("schema_version") ==
            "topo_adapt_selected_library_reconfiguration_v0_1",
            "unsupported_selected_library_protocol_schema")
    binding = protocol_fixture.get("model_binding", {})
    require(binding.get("schema_version") == model.get("schema_version"),
            "protocol_model_schema_binding_mismatch")
    model_sha = canonical_digest(model)
    require(binding.get("model_sha256") == model_sha,
            "protocol_model_digest_mismatch")

    # Re-run both the exact library optimizer and full-lattice benchmark.
    library_report = verify_mode_library_codesign(model, library_fixture)
    require(library_report.get("search_status") == "COMPLETE",
            "selected_library_search_incomplete")
    selected = library_report.get("selected_library")
    require(isinstance(selected, dict), "selected_connected_library_missing")
    lattice_report = verify_mode_lattice(model, lattice_fixture)
    require(lattice_report.get("search_status") == "COMPLETE",
            "full_lattice_search_incomplete")

    agents = list(parsed["agents"])
    modes = selected.get("modes")
    require(isinstance(modes, list) and modes, "selected_library_modes_missing")
    modes_by_id = {mode["mode_id"]: mode for mode in modes}
    require(len(modes_by_id) == len(modes), "selected_library_duplicate_mode_id")
    safe_vectors = library_report.get("safe_joint_action_count")
    require(safe_vectors == library_report.get("covered_safe_joint_action_count", safe_vectors),
            "selected_library_safe_vector_coverage_incomplete")

    oracle = SafetyOracle(model)
    safety_check = lambda state: oracle.check(state)["robust_viable"]
    epoch = protocol_fixture.get("protocol", {}).get("epoch", 1)
    max_events = protocol_fixture.get("protocol", {}).get(
        "max_events_per_transaction", 1000
    )

    route_histogram: dict[str, int] = {}
    install_events = ack_events = event_prefixes = unsafe_prefixes = 0
    ack_loss_trials = ack_loss_recovered = 0
    restart_trials = restart_recovered = 0
    naive_schedule_count = naive_safe_schedules = naive_unsafe_schedules = 0
    naive_pairs_with_unsafe_order = 0
    naive_order_histogram: dict[str, int] = {}
    maximum_events_per_route = 0
    completed_transactions = 0
    route_reports = []

    pair_routes = selected.get("pair_routes")
    require(isinstance(pair_routes, list), "selected_library_pair_routes_missing")
    expected_pairs = len(modes) * (len(modes) - 1)
    require(len(pair_routes) == expected_pairs, "selected_library_route_pair_count_mismatch")

    for pair_route in pair_routes:
        source_id = pair_route["source_mode_id"]
        target_id = pair_route["target_mode_id"]
        mode_path = pair_route["mode_path"]
        require(mode_path[0] == source_id and mode_path[-1] == target_id,
                "selected_route_endpoint_mismatch")
        route = Route.build(agents, mode_path, modes_by_id, model_sha)
        events = build_events(route, epoch=epoch)
        maximum_events_per_route = max(maximum_events_per_route, len(events))
        route_edges = len(mode_path) - 1
        route_histogram[str(route_edges)] = route_histogram.get(str(route_edges), 0) + 1
        install_indices = [
            i for i, event in enumerate(events) if event.get("kind") == "INSTALL"
        ]
        ack_indices = [
            i for i, event in enumerate(events) if event.get("kind") == "ACK_RECEIVED"
        ]
        install_events += len(install_indices)
        ack_events += len(ack_indices)

        engine = MigrationEngine(
            route, safety_check, epoch=epoch, max_events=max_events
        )
        for event in events:
            snapshot = engine.apply(event)
            event_prefixes += 1
            if not snapshot["final_state_robust_viable"]:
                unsafe_prefixes += 1
            require(snapshot["status"] not in {"REJECTED_EVENT", "UNKNOWN_PROTOCOL"},
                    f"selected_library_schedule_rejected:{source_id}:{target_id}:"
                    f"{snapshot['rejection_reason']}")
        require(engine.status == "COMPLETE", "selected_library_route_not_completed")
        require(engine.snapshot()["final_state_robust_viable"],
                "selected_library_route_final_state_unsafe")
        completed_transactions += 1

        # One dropped ACK per expected ACK, with deterministic checkpoint resume.
        for ack_index in ack_indices:
            ack_loss_trials += 1
            trial = MigrationEngine(
                route, safety_check, epoch=epoch, max_events=max_events
            )
            for prior in events[:ack_index]:
                trial.apply(prior)
            dropped = {**events[ack_index], "kind": "ACK_LOST"}
            report = trial.apply(dropped)
            require(report["final_state_robust_viable"], "unsafe_after_selected_ack_loss")
            require(trial.status not in {"REJECTED_EVENT", "UNKNOWN_PROTOCOL"},
                    "selected_ack_loss_event_rejected")
            resume_events(trial)
            require(trial.status == "COMPLETE" and
                    trial.snapshot()["final_state_robust_viable"],
                    "selected_ack_loss_recovery_failed")
            ack_loss_recovered += 1

        # Restart every participant at every nonterminal event prefix.
        for prefix_length in range(1, len(events)):
            prefix_probe = MigrationEngine(
                route, safety_check, epoch=epoch, max_events=max_events
            )
            for prior in events[:prefix_length]:
                prefix_probe.apply(prior)
                if prefix_probe.status in {"REJECTED_EVENT", "UNKNOWN_PROTOCOL", "COMPLETE"}:
                    break
            if prefix_probe.status in {"REJECTED_EVENT", "UNKNOWN_PROTOCOL", "COMPLETE"}:
                continue
            for agent in agents:
                restart_trials += 1
                trial = MigrationEngine(
                    route, safety_check, epoch=epoch, max_events=max_events
                )
                for prior in events[:prefix_length]:
                    trial.apply(prior)
                    if trial.status in {"REJECTED_EVENT", "UNKNOWN_PROTOCOL", "COMPLETE"}:
                        break
                if trial.status in {"REJECTED_EVENT", "UNKNOWN_PROTOCOL", "COMPLETE"}:
                    continue
                restarted = trial.apply({"kind": "RESTART", "agent": agent})
                require(restarted["final_state_robust_viable"],
                        "selected_restart_prefix_became_unsafe")
                resume_events(trial)
                require(trial.status == "COMPLETE" and
                        trial.snapshot()["final_state_robust_viable"],
                        "selected_restart_recovery_failed")
                restart_recovered += 1

        # Negative control: direct per-agent endpoint installation in all
        # possible agent orders, without the certified bridge protocol.
        source = {
            agent: tuple(modes_by_id[source_id]["action_sets"][agent])
            for agent in agents
        }
        target = {
            agent: tuple(modes_by_id[target_id]["action_sets"][agent])
            for agent in agents
        }
        unsafe_orders = 0
        for order in itertools.permutations(agents):
            naive_schedule_count += 1
            mixed = dict(source)
            schedule_safe = True
            for agent in order:
                mixed[agent] = target[agent]
                if not safety_check(mixed):
                    schedule_safe = False
                    unsafe_orders += 1
                    naive_unsafe_schedules += 1
                    break
            if schedule_safe:
                naive_safe_schedules += 1
        naive_order_histogram[str(unsafe_orders)] = (
            naive_order_histogram.get(str(unsafe_orders), 0) + 1
        )
        if unsafe_orders:
            naive_pairs_with_unsafe_order += 1

        route_reports.append({
            "source_mode_id": source_id,
            "target_mode_id": target_id,
            "mode_path": mode_path,
            "edge_count": route_edges,
            "install_count": len(install_indices),
            "acknowledgement_count": len(ack_indices),
            "event_count": len(events),
            "complete": True,
            "all_event_prefixes_safe": True,
        })

    result = {
        "search_status": "COMPLETE",
        "model_sha256": model_sha,
        "safe_joint_action_count": safe_vectors,
        "covered_safe_joint_action_count": library_report.get(
            "covered_safe_joint_action_count", safe_vectors
        ),
        "selected_mode_count": len(modes),
        "selected_library_undirected_edge_count": selected["undirected_edge_count"],
        "selected_library_directed_mode_pairs": expected_pairs,
        "selected_library_route_hop_histogram": dict(sorted(
            route_histogram.items(), key=lambda item: int(item[0])
        )),
        "selected_library_total_projection_installs": install_events,
        "selected_library_total_acknowledgements": ack_events,
        "selected_library_control_messages": install_events + ack_events,
        "maximum_events_per_route": maximum_events_per_route,
        "event_prefixes_checked": event_prefixes,
        "unsafe_prefixes": unsafe_prefixes,
        "completed_transactions": completed_transactions,
        "ack_loss_trials": ack_loss_trials,
        "ack_loss_recovered": ack_loss_recovered,
        "restart_trials": restart_trials,
        "restart_recovered": restart_recovered,
        "naive_agent_order_schedule_count": naive_schedule_count,
        "naive_agent_order_safe_schedule_count": naive_safe_schedules,
        "naive_agent_order_unsafe_schedule_count": naive_unsafe_schedules,
        "naive_pairs_with_unsafe_order": naive_pairs_with_unsafe_order,
        "naive_unsafe_order_histogram_by_pair": dict(sorted(
            naive_order_histogram.items(), key=lambda item: int(item[0])
        )),
        "full_lattice_mode_count": lattice_report["safe_mode_count"],
        "full_lattice_directed_mode_pairs": lattice_report["directed_pair_count"],
        "full_lattice_total_projection_installs": lattice_report["total_projection_installs"],
        "selected_library_install_reduction_percent": (
            100.0 * (
                1.0 - install_events / lattice_report["total_projection_installs"]
            )
            if lattice_report["total_projection_installs"] else 0.0
        ),
        "full_lattice_average_installs_per_route": (
            lattice_report["total_projection_installs"] /
            lattice_report["directed_pair_count"]
            if lattice_report["directed_pair_count"] else 0.0
        ),
        "selected_library_average_installs_per_route": (
            install_events / expected_pairs if expected_pairs else 0.0
        ),
        "per_route_install_reduction_percent": (
            100.0 * (
                1.0 -
                (install_events / expected_pairs) /
                (lattice_report["total_projection_installs"] /
                 lattice_report["directed_pair_count"])
            )
            if expected_pairs and lattice_report["directed_pair_count"] and
               lattice_report["total_projection_installs"] else 0.0
        ),
        "route_receipts": route_reports,
    }

    for key, expected in protocol_fixture.get("expected", {}).items():
        actual = result.get(key)
        if isinstance(expected, float):
            require(actual is not None and abs(actual - expected) < 1e-9,
                    f"known_answer_mismatch:{key}:got={actual!r}:expected={expected!r}")
        else:
            require(actual == expected,
                    f"known_answer_mismatch:{key}:got={actual!r}:expected={expected!r}")
    return result


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    model = json.loads((root / "fixtures" / "kcrv_three_agent_multi_observation_v0_1.json").read_text())
    lattice = json.loads((root / "fixtures" / "safe_mode_lattice_v0_1.json").read_text())
    library = json.loads((root / "fixtures" / "safe_mode_library_codesign_v0_1.json").read_text())
    protocol = json.loads((root / "fixtures" / "selected_library_reconfiguration_v0_1.json").read_text())
    report = verify_selected_library_migration(model, library, lattice, protocol)
    print(json.dumps(report, indent=2, sort_keys=True))
    print(
        f"PASS: {report['completed_transactions']} selected-library routes; "
        f"{report['unsafe_prefixes']} unsafe prefixes; "
        f"{report['ack_loss_recovered']}/{report['ack_loss_trials']} ACK-loss recoveries; "
        f"{report['restart_recovered']}/{report['restart_trials']} restart recoveries"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
