#!/usr/bin/env python3
"""Acknowledged, fail-closed migration across a certified safe-mode lattice.

The mode geometry and safety oracle are inherited from verify_safe_mode_lattice.
This reference protocol models versioned local installation, exact ACKs,
intermittent links, ACK loss, and fail-safe restart checkpoints. It is not
transport, cryptographic, liveness, or physical-actuation evidence.
"""
from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from verify_three_agent_kcrv import canonical_digest, validate_model
from verify_safe_mode_lattice import (
    ModeLatticeError,
    SafetyOracle,
    enumerate_safe_modes,
    intersection_bridge,
    shortest_mode_path,
    verify_mode_lattice,
)


class ReconfigurationError(ValueError):
    pass


class IgnoredMessage(Exception):
    """A stale, premature, or not-yet-applicable message with no state effect."""


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ReconfigurationError(reason)


@dataclass(frozen=True)
class Route:
    agents: tuple[str, ...]
    mode_path: tuple[str, ...]
    modes: dict[str, dict[str, tuple[str, ...]]]
    model_sha256: str
    route_sha256: str

    @classmethod
    def build(
        cls,
        agents: list[str],
        mode_path: list[str],
        modes: dict[str, dict[str, Any]],
        model_sha256: str,
    ) -> "Route":
        require(bool(mode_path), "empty_mode_path")
        require(all(mode_id in modes for mode_id in mode_path), "route_unknown_mode")
        normalized = {}
        for mode_id in set(mode_path):
            source = modes[mode_id].get("action_sets", modes[mode_id])
            require(isinstance(source, dict) and set(source) == set(agents),
                    f"route_mode_agent_set_mismatch:{mode_id}")
            normalized[mode_id] = {}
            for agent in agents:
                actions = tuple(source[agent])
                require(bool(actions), f"route_empty_projection:{mode_id}:{agent}")
                require(len(actions) == len(set(actions)),
                        f"route_duplicate_projection_action:{mode_id}:{agent}")
                normalized[mode_id][agent] = actions
        for left, right in zip(mode_path, mode_path[1:]):
            bridge, empty = intersection_bridge(agents, normalized[left], normalized[right])
            require(bridge is not None and not empty, "route_contains_unbridgeable_edge")
        payload = {
            "model_sha256": model_sha256,
            "mode_path": mode_path,
            "modes": {
                mode_id: {agent: list(normalized[mode_id][agent]) for agent in agents}
                for mode_id in sorted(normalized)
            },
        }
        return cls(
            tuple(agents), tuple(mode_path), normalized, model_sha256,
            canonical_digest(payload),
        )

    def edge(self, index: int):
        require(0 <= index < len(self.mode_path) - 1, "edge_index_out_of_range")
        source_id, target_id = self.mode_path[index:index + 2]
        bridge, empty = intersection_bridge(
            list(self.agents), self.modes[source_id], self.modes[target_id]
        )
        require(bridge is not None and not empty, "route_edge_has_no_bridge")
        return source_id, target_id, bridge

    def projection_sha256(self, agent: str, actions: tuple[str, ...]) -> str:
        return canonical_digest({
            "model_sha256": self.model_sha256,
            "agent": agent,
            "allowed_actions": list(actions),
        })


class MigrationEngine:
    """Stateful two-phase migration engine with a safety check after every mutation."""

    def __init__(
        self,
        route: Route,
        safety_check: Callable[[dict[str, tuple[str, ...]]], bool],
        epoch: int = 1,
        max_events: int = 10000,
    ) -> None:
        require(isinstance(epoch, int) and not isinstance(epoch, bool) and epoch > 0,
                "epoch_invalid")
        require(isinstance(max_events, int) and not isinstance(max_events, bool) and max_events > 0,
                "max_events_invalid")
        self.route = route
        self.safety_check = safety_check
        self.epoch = epoch
        self.max_events = max_events
        self.current = dict(route.modes[route.mode_path[0]])
        self.edge_index = 0
        self.phase = "NARROW" if len(route.mode_path) > 1 else "COMPLETE"
        self.status = "COMPLETE" if len(route.mode_path) == 1 else "IN_PROGRESS"
        self.link_up = False
        self.generations = {agent: 0 for agent in route.agents}
        self.acks: dict[str, dict[str, Any]] = {}
        self.receipts: list[dict[str, Any]] = []
        self.processed_event_count = 0
        self.install_count = 0
        self.ack_received_count = 0
        self.ack_lost_count = 0
        self.restart_count = 0
        self.link_up_count = 0
        self.link_down_count = 0
        self.unsafe_transition_count = 0
        self.ignored_stale_event_count = 0
        self.last_ignored_reason: str | None = None
        self.rejection_reason: str | None = None
        self._assert_safe("initial_mode_not_robustly_viable")

    def _edge_modes(self):
        source_id, target_id, bridge = self.route.edge(self.edge_index)
        return (
            self.route.modes[source_id],
            bridge,
            self.route.modes[target_id],
            source_id,
            target_id,
        )

    def _expected_actions(self, agent: str) -> tuple[str, ...]:
        source, bridge, target, _, _ = self._edge_modes()
        return bridge[agent] if self.phase == "NARROW" else target[agent]

    def _valid_ack(self, agent: str, actions: tuple[str, ...]) -> bool:
        ack = self.acks.get(agent)
        return bool(
            ack
            and ack.get("epoch") == self.epoch
            and ack.get("edge_index") == self.edge_index
            and ack.get("generation") == self.generations[agent]
            and ack.get("route_sha256") == self.route.route_sha256
            and ack.get("model_sha256") == self.route.model_sha256
            and ack.get("projection_sha256") == self.route.projection_sha256(agent, actions)
        )

    def _all_acked_for(self, projection: dict[str, tuple[str, ...]]) -> bool:
        return all(self._valid_ack(agent, projection[agent]) for agent in self.route.agents)

    def _assert_safe(self, reason: str) -> None:
        if not self.safety_check(dict(self.current)):
            self.unsafe_transition_count += 1
            raise ReconfigurationError(reason)

    def _finish_edge(self) -> None:
        source, bridge, target, source_id, target_id = self._edge_modes()
        self.receipts.append({
            "edge_index": self.edge_index,
            "source_mode_id": source_id,
            "target_mode_id": target_id,
            "bridge_action_sets": {a: list(bridge[a]) for a in self.route.agents},
            "target_action_sets": {a: list(target[a]) for a in self.route.agents},
            "all_target_projections_acknowledged": True,
            "robust_viable": True,
        })
        self.edge_index += 1
        self.acks.clear()
        if self.edge_index >= len(self.route.mode_path) - 1:
            self.phase = "COMPLETE"
            self.status = "COMPLETE"
        else:
            self.phase = "NARROW"

    def _advance_barrier(self) -> None:
        if self.phase == "NARROW":
            source, bridge, target, _, _ = self._edge_modes()
            if self._all_acked_for(bridge):
                # When bridge equals target, the narrow receipts are also
                # exact endpoint receipts and the edge can commit immediately.
                if self.current == target and self._all_acked_for(target):
                    self._finish_edge()
                else:
                    self.phase = "EXPAND"
        elif self.phase == "EXPAND":
            _, _, target, _, _ = self._edge_modes()
            if self.current == target and self._all_acked_for(target):
                self._finish_edge()

    def _validate_common(self, event: dict[str, Any], agent: str) -> None:
        require(event.get("agent") == agent, "event_agent_mismatch")
        # Validate the immutable transaction identity before deciding whether
        # a message is merely stale. A message from another model/route is not
        # an old duplicate; it is a binding failure.
        require(event.get("route_sha256") == self.route.route_sha256, "route_digest_mismatch")
        require(event.get("model_sha256") == self.route.model_sha256, "model_digest_mismatch")
        epoch = event.get("epoch")
        require(isinstance(epoch, int) and not isinstance(epoch, bool), "message_epoch_invalid")
        if epoch < self.epoch:
            raise IgnoredMessage("message_epoch_stale")
        require(epoch == self.epoch, "message_epoch_ahead")
        edge_index = event.get("edge_index")
        require(isinstance(edge_index, int) and not isinstance(edge_index, bool),
                "message_edge_index_invalid")
        if edge_index < self.edge_index:
            raise IgnoredMessage("message_edge_stale")
        require(edge_index == self.edge_index, "message_edge_ahead")
        generation = event.get("generation")
        require(isinstance(generation, int) and not isinstance(generation, bool),
                "message_generation_invalid")
        if generation < self.generations[agent]:
            raise IgnoredMessage("message_generation_stale")
        require(generation == self.generations[agent], "message_generation_ahead")

    def _validate_phase(self, event: dict[str, Any]) -> None:
        phase = event.get("phase")
        if phase in {"NARROW", "EXPAND"} and phase != self.phase:
            raise IgnoredMessage("message_phase_not_current")
        require(phase == self.phase, "message_phase_invalid")

    def _install(self, event: dict[str, Any]) -> None:
        agent = event.get("agent")
        require(agent in self.route.agents, "unknown_install_agent")
        require(self.link_up, "install_requires_link_up")
        self._validate_common(event, agent)
        self._validate_phase(event)
        actions = tuple(event.get("allowed_actions", []))
        expected = self._expected_actions(agent)
        require(actions == expected, "install_projection_not_current_phase_target")
        require(event.get("projection_sha256") == self.route.projection_sha256(agent, actions),
                "install_projection_digest_mismatch")
        proposed = dict(self.current)
        changed = proposed[agent] != actions
        proposed[agent] = actions
        if not self.safety_check(proposed):
            self.unsafe_transition_count += 1
            raise ReconfigurationError("unsafe_install_transition")
        self.current = proposed
        self.install_count += 1
        if changed:
            self.acks.pop(agent, None)
        self._assert_safe("unsafe_state_after_install")
        self._advance_barrier()

    def _ack(self, event: dict[str, Any], lost: bool) -> None:
        agent = event.get("agent")
        require(agent in self.route.agents, "unknown_ack_agent")
        require(self.link_up, "ack_requires_link_up")
        self._validate_common(event, agent)
        self._validate_phase(event)
        actions = self._expected_actions(agent)
        if self.current[agent] != actions:
            raise IgnoredMessage("ack_for_uninstalled_projection")
        digest = self.route.projection_sha256(agent, actions)
        require(event.get("projection_sha256") == digest,
                "stale_or_mismatched_projection_ack")
        if lost:
            self.ack_lost_count += 1
        else:
            self.ack_received_count += 1
            self.acks[agent] = {
                "epoch": self.epoch,
                "edge_index": self.edge_index,
                "generation": self.generations[agent],
                "route_sha256": self.route.route_sha256,
                "model_sha256": self.route.model_sha256,
                "projection_sha256": digest,
            }
        self._advance_barrier()

    def _restart(self, event: dict[str, Any]) -> None:
        agent = event.get("agent")
        require(agent in self.route.agents, "unknown_restart_agent")
        source, bridge, target, _, _ = self._edge_modes()
        # Narrowing states are subsets of source; expansion states are subsets
        # of target. These checkpoint fallbacks preserve the subset proof.
        fallback = source[agent] if self.phase == "NARROW" else bridge[agent]
        proposed = dict(self.current)
        proposed[agent] = fallback
        if not self.safety_check(proposed):
            self.unsafe_transition_count += 1
            raise ReconfigurationError("restart_fallback_not_safe")
        self.current = proposed
        self.generations[agent] += 1
        self.restart_count += 1
        self.acks.pop(agent, None)
        self._assert_safe("unsafe_state_after_restart")

    def apply(self, event: dict[str, Any]) -> dict[str, Any]:
        if self.status in {"REJECTED_EVENT", "UNKNOWN_PROTOCOL"}:
            return self.snapshot()
        if self.status == "COMPLETE" and (not isinstance(event, dict) or event.get("kind") != "LINK_DOWN"):
            return self.snapshot()
        if self.processed_event_count >= self.max_events:
            self.status = "UNKNOWN_PROTOCOL"
            self.rejection_reason = "event_cap_exceeded"
            return self.snapshot()
        self.processed_event_count += 1
        if not isinstance(event, dict):
            self.status = "UNKNOWN_PROTOCOL"
            self.rejection_reason = "event_not_object"
            return self.snapshot()
        kind = event.get("kind")
        try:
            if kind == "LINK_UP":
                self.link_up = True
                self.link_up_count += 1
            elif kind == "LINK_DOWN":
                self.link_up = False
                self.link_down_count += 1
            elif kind == "INSTALL":
                self._install(event)
            elif kind == "ACK_RECEIVED":
                self._ack(event, lost=False)
            elif kind == "ACK_LOST":
                self._ack(event, lost=True)
            elif kind == "RESTART":
                self._restart(event)
            else:
                self.status = "UNKNOWN_PROTOCOL"
                self.rejection_reason = f"unsupported_event_kind:{kind}"
                return self.snapshot()
        except IgnoredMessage as exc:
            self.ignored_stale_event_count += 1
            self.last_ignored_reason = str(exc)
            return self.snapshot()
        except ReconfigurationError as exc:
            self.status = "REJECTED_EVENT"
            self.rejection_reason = str(exc)
            return self.snapshot()
        if self.status != "COMPLETE":
            self.status = "IN_PROGRESS"
        return self.snapshot()

    def _is_currently_acked(self, agent: str) -> bool:
        return self._valid_ack(agent, self.current[agent])

    def snapshot(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "phase": self.phase,
            "edge_index": self.edge_index,
            "link_up": self.link_up,
            "current_action_sets": {a: list(self.current[a]) for a in self.route.agents},
            "generation_by_agent": dict(self.generations),
            "acknowledged_agents": sorted(
                a for a in self.route.agents if self._is_currently_acked(a)
            ),
            "ack_lost_count": self.ack_lost_count,
            "ack_received_count": self.ack_received_count,
            "install_count": self.install_count,
            "restart_count": self.restart_count,
            "link_up_count": self.link_up_count,
            "link_down_count": self.link_down_count,
            "processed_event_count": self.processed_event_count,
            "unsafe_transition_count": self.unsafe_transition_count,
            "ignored_stale_event_count": self.ignored_stale_event_count,
            "last_ignored_reason": self.last_ignored_reason,
            "final_state_robust_viable": self.safety_check(dict(self.current)),
            "completed_edge_count": len(self.receipts),
            "transition_receipts": list(self.receipts),
            "rejection_reason": self.rejection_reason,
        }


def build_events(route: Route, epoch: int = 1) -> list[dict[str, Any]]:
    """Build a deterministic successful schedule for all route edges."""
    events: list[dict[str, Any]] = [{"kind": "LINK_UP"}]
    generations = {agent: 0 for agent in route.agents}
    for edge_index in range(len(route.mode_path) - 1):
        source_id, target_id, bridge = route.edge(edge_index)
        source, target = route.modes[source_id], route.modes[target_id]

        def message(kind: str, agent: str, phase: str, actions: tuple[str, ...]) -> dict[str, Any]:
            return {
                "kind": kind,
                "agent": agent,
                "phase": phase,
                "epoch": epoch,
                "edge_index": edge_index,
                "generation": generations[agent],
                "route_sha256": route.route_sha256,
                "model_sha256": route.model_sha256,
                "allowed_actions": list(actions),
                "projection_sha256": route.projection_sha256(agent, actions),
            }

        for agent in route.agents:
            if source[agent] != bridge[agent]:
                events.append(message("INSTALL", agent, "NARROW", bridge[agent]))
        for agent in route.agents:
            events.append(message("ACK_RECEIVED", agent, "NARROW", bridge[agent]))
        for agent in route.agents:
            if bridge[agent] != target[agent]:
                events.append(message("INSTALL", agent, "EXPAND", target[agent]))
                events.append(message("ACK_RECEIVED", agent, "EXPAND", target[agent]))
    events.append({"kind": "LINK_DOWN"})
    return events


def resume_events(engine: MigrationEngine, max_steps: int = 10000) -> list[dict[str, Any]]:
    """Retry missing installs/ACKs from the current certified phase checkpoint."""
    require(isinstance(max_steps, int) and not isinstance(max_steps, bool) and max_steps > 0,
            "resume_step_cap_invalid")
    emitted: list[dict[str, Any]] = []
    steps = 0
    if engine.status in {"REJECTED_EVENT", "UNKNOWN_PROTOCOL"}:
        return emitted
    while engine.status != "COMPLETE":
        if steps >= max_steps or engine.processed_event_count >= engine.max_events:
            engine.status = "UNKNOWN_PROTOCOL"
            engine.rejection_reason = "resume_step_cap_exceeded"
            break
        if not engine.link_up:
            event = {"kind": "LINK_UP"}
            emitted.append(event)
            engine.apply(event)
            steps += 1
            continue
        phase_at_start = engine.phase
        for agent in engine.route.agents:
            if engine.status in {"COMPLETE", "REJECTED_EVENT", "UNKNOWN_PROTOCOL"}:
                break
            if engine.phase != phase_at_start:
                break
            expected = engine._expected_actions(agent)
            common = {
                "agent": agent,
                "phase": engine.phase,
                "epoch": engine.epoch,
                "edge_index": engine.edge_index,
                "generation": engine.generations[agent],
                "route_sha256": engine.route.route_sha256,
                "model_sha256": engine.route.model_sha256,
                "allowed_actions": list(expected),
                "projection_sha256": engine.route.projection_sha256(agent, expected),
            }
            if engine.current[agent] != expected:
                event = {"kind": "INSTALL", **common}
                emitted.append(event)
                engine.apply(event)
                steps += 1
                if engine.status in {"REJECTED_EVENT", "UNKNOWN_PROTOCOL"}:
                    break
                if engine.phase != phase_at_start:
                    break
            if not engine._valid_ack(agent, expected):
                event = {"kind": "ACK_RECEIVED", **common}
                emitted.append(event)
                engine.apply(event)
                steps += 1
                if engine.status in {"REJECTED_EVENT", "UNKNOWN_PROTOCOL"}:
                    break
                if engine.phase != phase_at_start:
                    break
        if engine.status in {"REJECTED_EVENT", "UNKNOWN_PROTOCOL"}:
            break
    return emitted


def verify_all_pair_migrations(
    model: dict[str, Any],
    fixture: dict[str, Any],
    candidate_cap: int = 10000,
    pair_cap: int = 50000,
) -> dict[str, Any]:
    parsed = validate_model(model)
    require(fixture.get("schema_version") == "topo_adapt_lattice_reconfiguration_v0_1",
            "unsupported_reconfiguration_schema")
    binding = fixture.get("model_binding", {})
    require(binding.get("schema_version") == model.get("schema_version"),
            "model_schema_binding_mismatch")
    model_sha = canonical_digest(model)
    require(binding.get("model_sha256") == model_sha, "model_binding_digest_mismatch")

    enumeration = enumerate_safe_modes(model, candidate_cap=candidate_cap)
    if enumeration["search_status"] != "COMPLETE":
        return {"search_status": "UNKNOWN_MODE_ENUMERATION",
                "candidate_rectangle_count": enumeration["candidate_rectangle_count"],
                "completed_transactions": None}
    modes = enumeration["safe_modes"]
    modes_by_id = {item["mode_id"]: item for item in modes}
    pair_count = len(modes) * (len(modes) - 1)
    if pair_count > pair_cap:
        return {"search_status": "UNKNOWN_PAIR_ENUMERATION",
                "safe_mode_count": len(modes), "ordered_mode_pairs": pair_count,
                "completed_transactions": None}

    oracle = SafetyOracle(model)
    safety_check = lambda state: oracle.check(state)["robust_viable"]
    route_edge_histogram: dict[str, int] = {}
    install_events = ack_events = control_messages = 0
    event_prefixes_checked = unsafe_prefixes = 0
    ack_loss_trials = ack_loss_recovered = 0
    restart_trials = restart_recovered = 0
    maximum_events_per_route = 0
    completed_transactions = 0
    naive_schedule_count = 0
    naive_safe_schedule_count = 0
    naive_unsafe_schedule_count = 0
    naive_pairs_with_unsafe_order = 0
    naive_pairs_safe_under_all_orders = 0
    naive_pairs_unsafe_under_all_orders = 0
    naive_unsafe_order_histogram: dict[str, int] = {}
    first_naive_counterexample = None

    agent_orders = list(itertools.permutations(parsed["agents"]))
    for source_id in sorted(modes_by_id):
        for target_id in sorted(modes_by_id):
            if source_id == target_id:
                continue

            # Baseline: update each agent directly to its endpoint projection,
            # in every possible agent order. Safe endpoints do not imply every
            # asynchronous intermediate mixture is safe.
            source_state = {
                agent: tuple(modes_by_id[source_id]["action_sets"][agent])
                for agent in parsed["agents"]
            }
            target_state = {
                agent: tuple(modes_by_id[target_id]["action_sets"][agent])
                for agent in parsed["agents"]
            }
            unsafe_orders_for_pair = 0
            for order in agent_orders:
                naive_schedule_count += 1
                mixed = dict(source_state)
                for agent in order:
                    mixed[agent] = target_state[agent]
                    naive_report = oracle.check(mixed)
                    if not naive_report["robust_viable"]:
                        unsafe_orders_for_pair += 1
                        naive_unsafe_schedule_count += 1
                        if first_naive_counterexample is None:
                            first_naive_counterexample = {
                                "source_mode_id": source_id,
                                "target_mode_id": target_id,
                                "agent_update_order": list(order),
                                "unsafe_partial_action_sets": {
                                    a: list(mixed[a]) for a in parsed["agents"]
                                },
                                "counterexamples": naive_report["unsafe_counterexamples"],
                            }
                        break
                else:
                    naive_safe_schedule_count += 1
            naive_unsafe_order_histogram[str(unsafe_orders_for_pair)] = (
                naive_unsafe_order_histogram.get(str(unsafe_orders_for_pair), 0) + 1
            )
            if unsafe_orders_for_pair:
                naive_pairs_with_unsafe_order += 1
            else:
                naive_pairs_safe_under_all_orders += 1
            if unsafe_orders_for_pair == len(agent_orders):
                naive_pairs_unsafe_under_all_orders += 1

            path = shortest_mode_path(modes_by_id, source_id, target_id, parsed["agents"])
            require(path is not None, "disconnected_safe_mode_graph")
            route = Route.build(parsed["agents"], path, modes_by_id, model_sha)
            events = build_events(route)
            maximum_events_per_route = max(maximum_events_per_route, len(events))
            route_edges = len(path) - 1
            route_edge_histogram[str(route_edges)] = route_edge_histogram.get(str(route_edges), 0) + 1
            install_indices = [i for i, event in enumerate(events) if event["kind"] == "INSTALL"]
            ack_indices = [i for i, event in enumerate(events) if event["kind"] == "ACK_RECEIVED"]
            install_events += len(install_indices)
            ack_events += len(ack_indices)
            control_messages += len(install_indices) + len(ack_indices)

            engine = MigrationEngine(route, safety_check,
                                     epoch=fixture.get("protocol", {}).get("epoch", 1),
                                     max_events=fixture.get("protocol", {}).get("max_events_per_transaction", 10000))
            for event in events:
                snapshot = engine.apply(event)
                event_prefixes_checked += 1
                if not snapshot["final_state_robust_viable"]:
                    unsafe_prefixes += 1
                require(snapshot["status"] not in {"REJECTED_EVENT", "UNKNOWN_PROTOCOL"},
                        f"valid_schedule_rejected:{source_id}:{target_id}:{snapshot['rejection_reason']}")
            require(engine.status == "COMPLETE", "valid_route_not_completed")
            completed_transactions += 1

            # Lose each exact ACK once, stop at that point, then resume from the
            # certified checkpoint. Lost ACKs never count as bridge completion.
            for ack_index in ack_indices:
                ack_loss_trials += 1
                trial = MigrationEngine(route, safety_check,
                                        epoch=fixture.get("protocol", {}).get("epoch", 1),
                                        max_events=fixture.get("protocol", {}).get("max_events_per_transaction", 10000))
                for prior in events[:ack_index]:
                    trial.apply(prior)
                lost = {**events[ack_index], "kind": "ACK_LOST"}
                lost_snapshot = trial.apply(lost)
                require(lost_snapshot["final_state_robust_viable"], "unsafe_state_after_ack_loss")
                require(trial.status not in {"REJECTED_EVENT", "UNKNOWN_PROTOCOL"},
                        "ACK_LOSS_EVENT_REJECTED")
                resume_events(trial)
                require(trial.status == "COMPLETE" and trial.snapshot()["final_state_robust_viable"],
                        "ACK_LOSS_RECOVERY_FAILED")
                ack_loss_recovered += 1

            # Restart each participant from every nonterminal event prefix.
            # This exercises both source fallback during NARROW and bridge
            # fallback during EXPAND, including same-bridge endpoint re-ACK.
            for prefix_length in range(1, len(events)):
                prefix_engine = MigrationEngine(route, safety_check,
                                                epoch=fixture.get("protocol", {}).get("epoch", 1),
                                                max_events=fixture.get("protocol", {}).get("max_events_per_transaction", 10000))
                for prior in events[:prefix_length]:
                    prefix_engine.apply(prior)
                    if prefix_engine.status in {"REJECTED_EVENT", "UNKNOWN_PROTOCOL", "COMPLETE"}:
                        break
                if prefix_engine.status in {"REJECTED_EVENT", "UNKNOWN_PROTOCOL", "COMPLETE"}:
                    continue
                for agent in parsed["agents"]:
                    restart_trials += 1
                    trial = MigrationEngine(route, safety_check,
                                            epoch=fixture.get("protocol", {}).get("epoch", 1),
                                            max_events=fixture.get("protocol", {}).get("max_events_per_transaction", 10000))
                    for prior in events[:prefix_length]:
                        trial.apply(prior)
                        if trial.status in {"REJECTED_EVENT", "UNKNOWN_PROTOCOL", "COMPLETE"}:
                            break
                    if trial.status in {"REJECTED_EVENT", "UNKNOWN_PROTOCOL", "COMPLETE"}:
                        continue
                    restarted = trial.apply({"kind": "RESTART", "agent": agent})
                    require(restarted["final_state_robust_viable"], "restart_prefix_became_unsafe")
                    resume_events(trial)
                    require(trial.status == "COMPLETE" and trial.snapshot()["final_state_robust_viable"],
                            "RESTART_RECOVERY_FAILED")
                    restart_recovered += 1

    result = {
        "search_status": "COMPLETE",
        "model_sha256": model_sha,
        "safe_mode_count": len(modes),
        "ordered_mode_pairs": pair_count,
        "completed_transactions": completed_transactions,
        "route_edge_histogram": dict(sorted(route_edge_histogram.items(), key=lambda item: int(item[0]))),
        "max_route_edges": max((int(x) for x in route_edge_histogram), default=0),
        "install_events": install_events,
        "acknowledgement_events": ack_events,
        "control_messages": control_messages,
        "maximum_events_per_route": maximum_events_per_route,
        "event_prefixes_checked": event_prefixes_checked,
        "unsafe_prefixes": unsafe_prefixes,
        "ack_loss_trials": ack_loss_trials,
        "ack_loss_recovered": ack_loss_recovered,
        "restart_trials": restart_trials,
        "restart_recovered": restart_recovered,
        "naive_agent_order_schedule_count": naive_schedule_count,
        "naive_agent_order_safe_schedule_count": naive_safe_schedule_count,
        "naive_agent_order_unsafe_schedule_count": naive_unsafe_schedule_count,
        "naive_pairs_with_unsafe_agent_order": naive_pairs_with_unsafe_order,
        "naive_pairs_safe_under_all_agent_orders": naive_pairs_safe_under_all_orders,
        "naive_pairs_unsafe_under_all_agent_orders": naive_pairs_unsafe_under_all_orders,
        "naive_unsafe_order_histogram_by_pair": dict(sorted(
            naive_unsafe_order_histogram.items(), key=lambda item: int(item[0]))),
        "first_naive_counterexample": first_naive_counterexample,
        "oracle_cache_entry_count": len(oracle._cache),
    }
    for key, expected in fixture.get("expected", {}).items():
        require(result.get(key) == expected,
                f"known_answer_mismatch:{key}:got={result.get(key)!r}:expected={expected!r}")
    return result


def verify_reconfiguration(
    model: dict[str, Any],
    lattice_fixture: dict[str, Any],
    protocol_fixture: dict[str, Any],
) -> dict[str, Any]:
    # Keep the existing mode graph known-answer verification in the same evidence chain.
    lattice_report = verify_mode_lattice(model, lattice_fixture)
    protocol_report = verify_all_pair_migrations(model, protocol_fixture)
    return {"lattice": lattice_report, "reconfiguration": protocol_report}


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    model = json.loads((root / "fixtures" / "kcrv_three_agent_multi_observation_v0_1.json").read_text())
    lattice = json.loads((root / "fixtures" / "safe_mode_lattice_v0_1.json").read_text())
    protocol = json.loads((root / "fixtures" / "lattice_reconfiguration_v0_1.json").read_text())
    report = verify_reconfiguration(model, lattice, protocol)
    print(json.dumps(report, indent=2, sort_keys=True))
    print(
        f"PASS: {report['reconfiguration']['completed_transactions']} transactions; "
        f"{report['reconfiguration']['unsafe_prefixes']} unsafe prefixes; "
        f"{report['reconfiguration']['ack_loss_recovered']}/"
        f"{report['reconfiguration']['ack_loss_trials']} ACK-loss recoveries; "
        f"{report['reconfiguration']['restart_recovered']}/"
        f"{report['reconfiguration']['restart_trials']} restart recoveries"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
