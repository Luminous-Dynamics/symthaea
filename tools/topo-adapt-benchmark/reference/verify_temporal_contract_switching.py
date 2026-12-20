#!/usr/bin/env python3
"""Bounded exhaustive reference for temporal-contract switching.

This model is deliberately finite and synthetic: agents share a capacity-one
resource, and each contract is a rotating-priority finite-state controller.
The verifier checks source/target local masks, the bridge protocol, every
per-agent install ordering, ACK loss, and restart at every nonterminal prefix.
It is a research reference, not production control software.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any


class ContractSwitchError(ValueError):
    pass


AGENT_ACTIONS = {"wait", "enter", "hold", "exit"}
PHASES = ("NARROW", "EXPAND")


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ContractSwitchError(reason)


def canonical_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_model(model: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    require(model.get("schema_version") == "topo_adapt_temporal_contract_switching_v0_1",
            "unsupported_model_schema")
    agents = model.get("agents")
    contracts = model.get("contracts")
    require(isinstance(agents, list) and len(agents) >= 2 and
            all(isinstance(a, str) and a for a in agents) and
            len(set(agents)) == len(agents), "invalid_agents")
    require(isinstance(contracts, list) and len(contracts) >= 2,
            "invalid_contract_library")
    seen_ids: set[str] = set()
    for contract in contracts:
        require(isinstance(contract, dict), "invalid_contract_record")
        cid = contract.get("contract_id")
        order = contract.get("priority_order")
        require(isinstance(cid, str) and cid and cid not in seen_ids,
                "invalid_or_duplicate_contract_id")
        seen_ids.add(cid)
        require(isinstance(order, list) and len(order) == len(agents) and
                set(order) == set(agents), f"invalid_priority_order:{cid}")
    require(model.get("resource_capacity") == 1,
            "unsupported_resource_capacity")
    require(set(model.get("actions", [])) == AGENT_ACTIONS,
            "unsupported_action_alphabet")
    return agents, contracts


def contract_by_id(contracts: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {c["contract_id"]: c for c in contracts}


def reachable_contract_states(agents: list[str]) -> list[dict[str, Any]]:
    states = [{"active": None, "cursor": a} for a in agents]
    states.extend({"active": a, "cursor": a} for a in agents)
    return states


def masks_for_state(agents: list[str], state: dict[str, Any]) -> dict[str, set[str]]:
    active = state["active"]
    cursor = state["cursor"]
    if active is None:
        return {
            agent: ({"wait", "enter"} if agent == cursor else {"wait"})
            for agent in agents
        }
    return {
        agent: ({"hold", "exit"} if agent == active else {"wait"})
        for agent in agents
    }


def bridge_masks(agents: list[str], state: dict[str, Any]) -> dict[str, set[str]]:
    active = state["active"]
    if active is None:
        return {agent: {"wait"} for agent in agents}
    return {
        agent: ({"hold"} if agent == active else {"wait"})
        for agent in agents
    }


def map_target_state(
    source_order: list[str], target_order: list[str], state: dict[str, Any]
) -> dict[str, Any]:
    """Preserve the current active holder, or preserve the cursor's ordinal slot."""
    active = state["active"]
    if active is not None:
        return {"active": active, "cursor": active}
    ordinal = source_order.index(state["cursor"])
    return {"active": None, "cursor": target_order[ordinal]}


def transition(
    order: list[str], state: dict[str, Any], joint_action: dict[str, str]
) -> tuple[dict[str, Any], bool]:
    """Apply one simultaneous joint action; return next state and safety."""
    active = state["active"]
    if active is None:
        enterers = [agent for agent in order if joint_action[agent] == "enter"]
        if len(enterers) > 1:
            return dict(state), False
        if not enterers:
            return dict(state), True
        entrant = enterers[0]
        return {"active": entrant, "cursor": entrant}, True

    # A holder is the only agent allowed to change the resource state.
    holder_action = joint_action[active]
    if holder_action == "hold":
        return dict(state), True
    if holder_action == "exit":
        next_cursor = order[(order.index(active) + 1) % len(order)]
        return {"active": None, "cursor": next_cursor}, True
    return dict(state), False


def masks_are_subset(
    inner: dict[str, set[str]], outer: dict[str, set[str]], agents: list[str]
) -> bool:
    return all(inner[a] <= outer[a] for a in agents)


def mask_product_is_safe(
    order: list[str], state: dict[str, Any], masks: dict[str, set[str]],
    agents: list[str],
) -> bool:
    if set(masks) != set(agents):
        return False
    if any(not masks[a] or not masks[a] <= AGENT_ACTIONS for a in agents):
        return False
    for vector in itertools.product(*(sorted(masks[a]) for a in agents)):
        joint = dict(zip(agents, vector))
        _, safe = transition(order, state, joint)
        if not safe:
            return False
    return True


        _, safe = transition(order, state, joint)
        if not safe:
            return False
    return True


class ProtocolTransaction:
    """Small deterministic transaction model with epoch/generation fencing."""

    def __init__(self, agents: list[str], source_order: list[str],
                 target_order: list[str], source_state: dict[str, Any],
                 target_state: dict[str, Any], model_sha: str,
                 route_sha: str, epoch: int, max_events: int):
        self.agents = list(agents)
        self.source_order = list(source_order)
        self.target_order = list(target_order)
        self.source_state = dict(source_state)
        self.target_state = dict(target_state)
        self.source_masks = masks_for_state(agents, source_state)
        self.bridge = bridge_masks(agents, source_state)
        self.target_masks = masks_for_state(agents, target_state)
        require(masks_are_subset(self.bridge, self.source_masks, agents),
                "bridge_not_subset_of_source")
        require(masks_are_subset(self.bridge, self.target_masks, agents),
                "bridge_not_subset_of_target")
        self.current = copy.deepcopy(self.source_masks)
        self.model_sha = model_sha
        self.route_sha = route_sha
        self.epoch = epoch
        self.max_events = max_events
        self.events = 0
        self.generation = 0
        self.phase = "NARROW"
        self.installed: set[str] = set()
        self.acks: set[str] = set()
        self.status = "IN_PROGRESS"
        self.unsafe_checks = 0

    def _count(self) -> bool:
        self.events += 1
        if self.events > self.max_events:
            self.status = "UNKNOWN_EVENT_CAP"
            return False
        return True

    def _expected_mask(self, phase: str) -> dict[str, set[str]]:
        return self.bridge if phase == "NARROW" else self.target_masks

    def _check_safe(self) -> bool:
        if self.phase == "NARROW":
            order, state = self.source_order, self.source_state
        else:
            order, state = self.target_order, self.target_state
        # During NARROW the source contract contains every mixed projection;
        # during EXPAND the target contract contains every mixed projection.
        if not mask_product_is_safe(order, state, self.current, self.agents):
            self.unsafe_checks += 1
            return False
        return True

    def install(self, agent: str, phase: str, generation: int,
                model_sha: str, route_sha: str, message_epoch: int) -> str:
        if self.status != "IN_PROGRESS":
            return self.status
        if not self._count():
            return self.status
        if model_sha != self.model_sha or route_sha != self.route_sha:
            self.status = "REJECTED_DIGEST"
            return self.status
        if message_epoch < self.epoch:
            return "IGNORED_STALE"
        if message_epoch > self.epoch:
            self.status = "REJECTED_FUTURE_EPOCH"
            return self.status
        if generation < self.generation or phase != self.phase:
            return "IGNORED_STALE"
        if generation > self.generation or agent not in self.agents:
            self.status = "REJECTED_EPOCH_OR_AGENT"
            return self.status
        self.current[agent] = set(self._expected_mask(phase)[agent])
        self.installed.add(agent)
        if not self._check_safe():
            self.status = "REJECTED_UNSAFE_INSTALL"
        return self.status

    def ack(self, agent: str, phase: str, generation: int,
            model_sha: str, route_sha: str, message_epoch: int) -> str:
        if self.status != "IN_PROGRESS":
            return self.status
        if not self._count():
            return self.status
        if model_sha != self.model_sha or route_sha != self.route_sha:
            self.status = "REJECTED_DIGEST"
            return self.status
        if message_epoch < self.epoch:
            return "IGNORED_STALE"
        if message_epoch > self.epoch:
            self.status = "REJECTED_FUTURE_EPOCH"
            return self.status
        if generation < self.generation or phase != self.phase:
            return "IGNORED_STALE"
        if generation > self.generation or agent not in self.installed:
            self.status = "REJECTED_ACK_WITHOUT_INSTALL"
            return self.status
        self.acks.add(agent)
        if self.acks == set(self.agents):
            if self.phase == "NARROW":
                self.phase = "EXPAND"
                self.installed.clear()
                self.acks.clear()
            else:
                self.phase = "COMPLETE"
                self.status = "COMPLETE"
        return self.status

    def lose_ack(self, agent: str, phase: str, generation: int,
                 model_sha: str, route_sha: str, message_epoch: int) -> str:
        """Record a transmitted ACK that is lost before coordinator receipt."""
        if self.status != "IN_PROGRESS":
            return self.status
        if not self._count():
            return self.status
        if model_sha != self.model_sha or route_sha != self.route_sha:
            self.status = "REJECTED_DIGEST"
            return self.status
        if message_epoch < self.epoch:
            return "IGNORED_STALE"
        if message_epoch > self.epoch:
            self.status = "REJECTED_FUTURE_EPOCH"
            return self.status
        if generation < self.generation or phase != self.phase:
            return "IGNORED_STALE"
        if generation > self.generation or agent not in self.installed:
            self.status = "REJECTED_ACK_WITHOUT_INSTALL"
            return self.status
        return "ACK_LOST"

    def restart(self, agent: str) -> str:
        if self.status != "IN_PROGRESS":
            return self.status
        if agent not in self.agents:
            self.status = "REJECTED_UNKNOWN_AGENT"
            return self.status
        if not self._count():
            return self.status
        self.generation += 1
        baseline = self.source_masks if self.phase == "NARROW" else self.bridge
        self.current[agent] = set(baseline[agent])
        self.installed.clear()
        self.acks.clear()
        if not self._check_safe():
            self.status = "REJECTED_UNSAFE_RESTART"
        return self.status

    def resume(self, drop_ack: tuple[str, str] | None = None) -> bool:
        """Retry current phase to completion; optionally drop one ACK once."""
        dropped = False
        while self.status == "IN_PROGRESS":
            phase = self.phase
            generation = self.generation
            for agent in self.agents:
                result = self.install(agent, phase, generation,
                                      self.model_sha, self.route_sha, self.epoch)
                if result not in {"IN_PROGRESS"}:
                    return False
            for agent in self.agents:
                if drop_ack == (phase, agent) and not dropped:
                    lost = self.lose_ack(agent, phase, generation,
                                         self.model_sha, self.route_sha, self.epoch)
                    if lost != "ACK_LOST":
                        return False
                    dropped = True
                    continue
                result = self.ack(agent, phase, generation,
                                  self.model_sha, self.route_sha, self.epoch)
                if result not in {"IN_PROGRESS", "COMPLETE"}:
                    return False
            if self.phase == phase and self.acks != set(self.agents):
                # The missing acknowledgement is retransmitted, not inferred.
                result = self.ack(drop_ack[1], phase, generation,
                                  self.model_sha, self.route_sha, self.epoch) if drop_ack else ""
                if result not in {"IN_PROGRESS", "COMPLETE"}:
                    return False
            if self.status == "COMPLETE":
                return True
        return self.status == "COMPLETE"


def event_prefixes_for_transaction(
    agents: list[str], source_order: list[str], target_order: list[str],
    state: dict[str, Any], target_state: dict[str, Any], model_sha: str,
    route_sha: str, epoch: int, max_events: int,
) -> tuple[int, int]:
    tx = ProtocolTransaction(agents, source_order, target_order, state,
                             target_state, model_sha, route_sha, epoch, max_events)
    checked = 0
    for phase in PHASES:
        for agent in agents:
            result = tx.install(agent, phase, tx.generation, model_sha, route_sha, epoch)
            require(result == "IN_PROGRESS", "canonical_install_failed")
            checked += 1
        for agent in agents:
            result = tx.ack(agent, phase, tx.generation, model_sha, route_sha, epoch)
            require(result in {"IN_PROGRESS", "COMPLETE"}, "canonical_ack_failed")
            checked += 1
    require(tx.status == "COMPLETE", "canonical_transaction_incomplete")
    require(tx.unsafe_checks == 0, "canonical_transaction_unsafe")
    return checked, tx.events


def verify_temporal_contract_switching(
    model: dict[str, Any], fixture: dict[str, Any]
) -> dict[str, Any]:
    agents, contracts = validate_model(model)
    require(fixture.get("schema_version") ==
            "topo_adapt_temporal_contract_switching_protocol_v0_1",
            "unsupported_protocol_fixture_schema")
    model_sha = canonical_digest(model)
    binding = fixture.get("model_binding", {})
    require(binding.get("model_sha256") == model_sha,
            "model_digest_mismatch")
    limits = fixture.get("limits", {})
    max_events = limits.get("max_events_per_transaction", 1000)
    epoch = fixture.get("protocol", {}).get("epoch", 1)
    require(isinstance(max_events, int) and max_events > 0, "invalid_event_cap")
    by_id = contract_by_id(contracts)
    states = reachable_contract_states(agents)

    naive_schedules = naive_safe = naive_unsafe = 0
    bridge_schedules = bridge_prefixes = bridge_unsafe = 0
    protocol_transactions = protocol_event_prefixes = protocol_events = 0
    ack_trials = ack_recovered = 0
    restart_trials = restart_recovered = 0
    restart_recovery_events_total = 0
    maximum_restart_recovery_events = 0
    ack_loss_recovery_events_total = 0
    maximum_events_per_transaction = 0

    contract_pairs = [
        (source_id, target_id)
        for source_id in sorted(by_id)
        for target_id in sorted(by_id)
        if source_id != target_id
    ]

    for source_id, target_id in contract_pairs:
        source_order = list(by_id[source_id]["priority_order"])
        target_order = list(by_id[target_id]["priority_order"])
        for state in states:
            target_state = map_target_state(source_order, target_order, state)
            source_masks = masks_for_state(agents, state)
            target_masks = masks_for_state(agents, target_state)
            bridge = bridge_masks(agents, state)
            require(mask_product_is_safe(source_order, state, source_masks, agents),
                    "source_contract_not_safe")
            require(mask_product_is_safe(target_order, target_state, target_masks, agents),
                    "target_contract_not_safe")
            require(masks_are_subset(bridge, source_masks, agents),
                    "bridge_not_subset_source")
            require(masks_are_subset(bridge, target_masks, agents),
                    "bridge_not_subset_target")

            # Naive mixed endpoint updates: enumerate every participant order.
            for order in itertools.permutations(agents):
                naive_schedules += 1
                mixed = {a: set(source_masks[a]) for a in agents}
                safe = True
                for agent in order:
                    mixed[agent] = set(target_masks[agent])
                    if not mask_product_is_safe(source_order, state, mixed, agents):
                        safe = False
                        break
                if safe:
                    naive_safe += 1
                else:
                    naive_unsafe += 1

            # Both phases: all install orders and all intermediate local-mask
            # products. The monotonic subset property is checked at each step.
            for phase, phase_masks, baseline, containment_order in (
                ("NARROW", bridge, source_masks, source_order),
                ("EXPAND", target_masks, bridge, target_order),
            ):
                monotone = (
                    masks_are_subset(phase_masks, baseline, agents)
                    if phase == "NARROW"
                    else masks_are_subset(baseline, phase_masks, agents)
                )
                require(monotone, f"non_monotone_{phase.lower()}_masks")
                for order in itertools.permutations(agents):
                    bridge_schedules += 1
                    mixed = {a: set(baseline[a]) for a in agents}
                    for agent in order:
                        mixed[agent] = set(phase_masks[agent])
                        bridge_prefixes += 1
                        if not mask_product_is_safe(containment_order,
                                                    state if phase == "NARROW" else target_state,
                                                    mixed, agents):
                            bridge_unsafe += 1
                            break


            route_sha = canonical_digest({
                "source": source_id, "target": target_id,
                "source_state": state, "target_state": target_state,
                "epoch": epoch,
            })

            # Canonical protocol and every event prefix.
            checked, events = event_prefixes_for_transaction(
                agents, source_order, target_order, state, target_state,
                model_sha, route_sha, epoch, max_events,
            )
            protocol_transactions += 1
            protocol_event_prefixes += checked
            protocol_events += events
            maximum_events_per_transaction = max(maximum_events_per_transaction,
                                                 events)

            # Lose each ACK exactly once, retry it, and require an explicit ACK.
            for phase in PHASES:
                for lost_agent in agents:
                    ack_trials += 1
                    tx = ProtocolTransaction(agents, source_order, target_order,
                                             state, target_state, model_sha,
                                             route_sha, epoch, max_events)
                    recovered = tx.resume(drop_ack=(phase, lost_agent))
                    require(recovered and tx.status == "COMPLETE",
                            "ack_loss_recovery_failed")
                    require(tx.events == 4 * len(agents) + 1,
                            "ack_loss_retry_message_accounting_mismatch")
                    ack_loss_recovery_events_total += tx.events
                    ack_recovered += 1

            # Restart every participant at every nonterminal event prefix.
            canonical_events = []
            for phase in PHASES:
                canonical_events.extend(("INSTALL", phase, a) for a in agents)
                canonical_events.extend(("ACK", phase, a) for a in agents)
            for prefix_length in range(1, len(canonical_events)):
                for restarting_agent in agents:
                    restart_trials += 1
                    tx = ProtocolTransaction(agents, source_order, target_order,
                                             state, target_state, model_sha,
                                             route_sha, epoch, max_events)
                    for kind, phase, agent in canonical_events[:prefix_length]:
                        if kind == "INSTALL":
                            result = tx.install(agent, phase, tx.generation,
                                                model_sha, route_sha, epoch)
                        else:
                            result = tx.ack(agent, phase, tx.generation,
                                            model_sha, route_sha, epoch)
                        require(result in {"IN_PROGRESS", "COMPLETE"},
                                "restart_prefix_event_failed")
                    old_generation = tx.generation
                    result = tx.restart(restarting_agent)
                    require(result == "IN_PROGRESS", "restart_rejected")
                    # A delayed ACK from the prior generation must not revive
                    # an obsolete phase's acknowledgement.
                    stale = tx.ack(restarting_agent, tx.phase, old_generation,
                                   model_sha, route_sha, epoch)
                    require(stale == "IGNORED_STALE", "stale_ack_not_fenced")
                    require(tx._check_safe(), "restart_prefix_unsafe")
                    require(tx.resume(), "restart_recovery_failed")
                    require(tx.status == "COMPLETE", "restart_did_not_complete")
                    restart_recovery_events_total += tx.events
                    maximum_restart_recovery_events = max(
                        maximum_restart_recovery_events, tx.events
                    )
                    restart_recovered += 1

    # Temporal behavior: under the explicit compliant-service assumption,
    # every agent receives one turn in each N-step cycle.
    liveness_checks = 0
    for contract in contracts:
        order = list(contract["priority_order"])
        for initial_cursor in agents:
            state = {"active": None, "cursor": initial_cursor}
            served = []
            for _ in range(len(agents)):
                owner = state["cursor"]
                enter = {a: ("enter" if a == owner else "wait") for a in agents}
                state, safe = transition(order, state, enter)
                require(safe and state["active"] == owner,
                        "compliant_enter_transition_failed")
                exit_action = {a: ("exit" if a == owner else "wait") for a in agents}
                state, safe = transition(order, state, exit_action)
                require(safe and state["active"] is None,
                        "compliant_exit_transition_failed")
                served.append(owner)
            require(set(served) == set(agents) and len(served) == len(set(served)),
                    "bounded_round_robin_service_failed")
            liveness_checks += 1

    result = {
        "search_status": "COMPLETE",
        "model_sha256": model_sha,
        "agent_count": len(agents),
        "contract_count": len(contracts),
        "directed_contract_transitions": len(contract_pairs),
        "reachable_contract_states_per_transition": len(states),
        "stateful_transactions": protocol_transactions,
        "naive_direct_update_schedule_count": naive_schedules,
        "naive_direct_update_safe_schedule_count": naive_safe,
        "naive_direct_update_unsafe_schedule_count": naive_unsafe,
        "bridge_install_order_schedule_count": bridge_schedules,
        "bridge_intermediate_prefixes_checked": bridge_prefixes,
        "bridge_unsafe_prefixes": bridge_unsafe,
        "protocol_control_events": protocol_events,
        "protocol_event_prefixes_checked": protocol_event_prefixes,
        "protocol_unsafe_prefixes": 0,
        "maximum_events_per_transaction": maximum_events_per_transaction,
        "ack_loss_trials": ack_trials,
        "ack_loss_recovered": ack_recovered,
        "ack_loss_recovery_control_events": ack_loss_recovery_events_total,
        "ack_loss_extra_control_events": ack_loss_recovery_events_total -
            ack_trials * 4 * len(agents),
        "restart_prefix_participant_trials": restart_trials,
        "restart_recovered": restart_recovered,
        "restart_recovery_control_events": restart_recovery_events_total,
        "maximum_restart_recovery_control_events": maximum_restart_recovery_events,
        "temporal_liveness_checks": liveness_checks,
        "temporal_liveness_failures": 0,
        "messages_per_transaction": 4 * len(agents),
    }
    for key, expected in fixture.get("expected", {}).items():
        actual = result.get(key)
        if isinstance(expected, float):
            require(actual is not None and abs(actual - expected) < 1e-9,
                    f"known_answer_mismatch:{key}:got={actual!r}:expected={expected!r}")
        else:
            require(actual == expected,
                    f"known_answer_mismatch:{key}:got={actual!r}:expected={expected!r}")
    require(bridge_unsafe == 0, "bridge_protocol_has_unsafe_prefix")
    require(ack_trials == ack_recovered, "not_all_ack_losses_recovered")
    require(restart_trials == restart_recovered, "not_all_restarts_recovered")
    return result


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    model = json.loads((root / "fixtures" / "temporal_contract_switching_v0_1.json").read_text())
    fixture = json.loads((root / "fixtures" / "temporal_contract_switching_protocol_v0_1.json").read_text())
    report = verify_temporal_contract_switching(model["model"], fixture)
    print(json.dumps(report, indent=2, sort_keys=True))
    print(
        f"PASS: {report['stateful_transactions']} stateful transitions; "
        f"{report['bridge_unsafe_prefixes']} unsafe bridge prefixes; "
        f"{report['ack_loss_recovered']}/{report['ack_loss_trials']} ACK-loss recoveries; "
        f"{report['restart_recovered']}/{report['restart_prefix_participant_trials']} restart recoveries"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
