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


