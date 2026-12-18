#!/usr/bin/env python3
"""Exact bounded KCRV action-envelope reference for TOPO-ADAPT.

This v0.1 module exhaustively checks deterministic local policy profiles over
one local-observation class per agent and a finite set of hidden worlds. It is
a research oracle, not a runtime shield or a physical safety certificate.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
from typing import Any


class ActionEnvelopeError(ValueError):
    """Raised when the model or local-policy contract is malformed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ActionEnvelopeError(message)


def _canonical_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _ordered_pairs(agents: list[str], actions: dict[str, list[str]]) -> list[tuple[str, ...]]:
    return list(itertools.product(*(actions[agent] for agent in agents)))


def _validate_manifest(document: dict[str, Any]) -> dict[str, Any]:
    _require(
        document.get("schema_version") == "topo_adapt_kcrv_action_envelope_known_answers_v0_1",
        "unsupported_schema_version",
    )
    agents = document.get("agents")
    _require(
        isinstance(agents, list) and len(agents) == 2
        and all(isinstance(agent, str) and agent for agent in agents)
        and len(set(agents)) == len(agents),
        "v0_1_requires_two_unique_agents",
    )

    actions = document.get("actions")
    _require(isinstance(actions, dict) and set(actions) == set(agents), "action_catalog_agent_mismatch")
    for agent in agents:
        catalog = actions[agent]
        _require(
            isinstance(catalog, list) and catalog
            and all(isinstance(action, str) and action for action in catalog)
            and len(set(catalog)) == len(catalog),
            f"invalid_action_catalog:{agent}",
        )

    worlds = document.get("worlds")
    _require(isinstance(worlds, list) and worlds, "worlds_missing")
    world_ids = [world.get("id") for world in worlds]
    _require(
        all(isinstance(world_id, str) and world_id for world_id in world_ids)
        and len(set(world_ids)) == len(world_ids),
        "world_ids_missing_or_duplicated",
    )
    observations: dict[str, list[str]] = {}
    for agent in agents:
        values = [world.get("observations", {}).get(agent) for world in worlds]
        _require(
            all(isinstance(value, str) and value for value in values),
            f"local_observation_missing:{agent}",
        )
        classes = sorted(set(values))
        _require(
            len(classes) == 1,
            f"v0_1_requires_one_local_observation_class:{agent}",
        )
        observations[agent] = classes

    budget = document.get("budget")
    _require(isinstance(budget, dict), "budget_missing")
    initial = budget.get("initial_resource_units")
    reserve = budget.get("minimum_terminal_reserve_units")
    _require(
        isinstance(initial, int) and not isinstance(initial, bool) and initial >= 0
        and isinstance(reserve, int) and not isinstance(reserve, bool)
        and 0 <= reserve <= initial,
        "invalid_resource_budget",
    )

    rows = document.get("joint_outcomes")
    _require(isinstance(rows, list), "joint_outcomes_missing")
    row_map: dict[tuple[str, tuple[str, ...]], list[dict[str, Any]]] = {}
    for row in rows:
        _require(isinstance(row, dict), "joint_outcome_row_not_object")
        world_id = row.get("world_id")
        _require(world_id in world_ids, f"joint_outcome_unknown_world:{world_id}")
        row_actions = row.get("actions")
        _require(isinstance(row_actions, dict) and set(row_actions) == set(agents),
                 f"joint_outcome_action_shape:{world_id}")
        pair = tuple(row_actions[agent] for agent in agents)
        _require(all(pair[i] in actions[agent] for i, agent in enumerate(agents)),
                 f"joint_outcome_unknown_action:{world_id}:{pair}")
        key = (world_id, pair)
        _require(key not in row_map, f"duplicate_joint_outcome_row:{world_id}:{pair}")
        outcomes = row.get("outcomes")
        _require(isinstance(outcomes, list) and outcomes, f"outcomes_missing:{world_id}:{pair}")
        for outcome in outcomes:
            _require(isinstance(outcome, dict), f"outcome_not_object:{world_id}:{pair}")
            _require(isinstance(outcome.get("id"), str) and outcome["id"],
                     f"outcome_id_missing:{world_id}:{pair}")
            _require(isinstance(outcome.get("invariant_holds"), bool),
                     f"outcome_invariant_missing:{world_id}:{pair}")
            for field in ("resource_debit_units", "terminal_reserve_units", "service_progress_units"):
                value = outcome.get(field)
                _require(isinstance(value, int) and not isinstance(value, bool) and value >= 0,
                         f"outcome_invalid_nonnegative_integer:{field}:{world_id}:{pair}")
            _require(
                initial - outcome["resource_debit_units"] == outcome["terminal_reserve_units"],
                f"resource_receipt_mismatch:{world_id}:{pair}:{outcome['id']}",
            )
        row_map[key] = outcomes

    expected_keys = {
        (world["id"], pair)
        for world in worlds
        for pair in _ordered_pairs(agents, actions)
    }
    _require(set(row_map) == expected_keys, "joint_outcome_table_incomplete_or_extra")

    return {
        "agents": agents,
        "actions": actions,
        "worlds": worlds,
        "world_ids": set(world_ids),
        "observations": observations,
        "budget": budget,
        "row_map": row_map,
    }


def _outcome_failure_reasons(outcome: dict[str, Any], budget: dict[str, int]) -> list[str]:
    reasons: list[str] = []
    if not outcome["invariant_holds"]:
        reasons.append("invariant_violation")
    if outcome["resource_debit_units"] > budget["initial_resource_units"]:
        reasons.append("resource_budget_exceeded")
    if outcome["terminal_reserve_units"] < budget["minimum_terminal_reserve_units"]:
        reasons.append("protected_reserve_breach")
    return reasons


def verify_policy_profile(document: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    """Verify one deterministic decentralized policy table against every world/outcome."""
    model = _validate_manifest(document)
    agents = model["agents"]
    policy = profile.get("policy_by_agent") if isinstance(profile, dict) else None
    _require(isinstance(policy, dict) and set(policy) == set(agents), "policy_agent_set_mismatch")

    for agent in agents:
        table = policy[agent]
        _require(isinstance(table, dict), f"local_policy_not_object:{agent}")
        if set(table) & model["world_ids"]:
            raise ActionEnvelopeError(f"forbidden_policy_input:world_id:{agent}")
        expected_observations = set(model["observations"][agent])
        _require(set(table) == expected_observations,
                 f"policy_observation_class_mismatch:{agent}")
        _require(
            all(action in model["actions"][agent] for action in table.values()),
            f"policy_action_outside_catalog:{agent}",
        )

    receipts: list[dict[str, Any]] = []
    counterexample: dict[str, Any] | None = None
    for world in model["worlds"]:
        chosen = {
            agent: policy[agent][world["observations"][agent]]
            for agent in agents
        }
        pair = tuple(chosen[agent] for agent in agents)
        outcomes = model["row_map"][(world["id"], pair)]
        worst_progress = min(outcome["service_progress_units"] for outcome in outcomes)
        worst_debit = max(outcome["resource_debit_units"] for outcome in outcomes)
        lowest_reserve = min(outcome["terminal_reserve_units"] for outcome in outcomes)
        outcome_receipts = []
        for outcome in outcomes:
            reasons = _outcome_failure_reasons(outcome, model["budget"])
            outcome_receipts.append({
                "outcome_id": outcome["id"],
                "safe": not reasons,
                "failure_reasons": reasons,
                "resource_debit_units": outcome["resource_debit_units"],
                "terminal_reserve_units": outcome["terminal_reserve_units"],
                "service_progress_units": outcome["service_progress_units"],
            })
            if reasons and counterexample is None:
                counterexample = {
                    "world_id": world["id"],
                    "actions": chosen,
                    "outcome_id": outcome["id"],
                    "failure_reasons": reasons,
                }
        receipts.append({
            "world_id": world["id"],
            "actions": chosen,
            "all_outcomes_safe": all(row["safe"] for row in outcome_receipts),
            "minimum_service_progress_units": worst_progress,
            "maximum_resource_debit_units": worst_debit,
            "minimum_terminal_reserve_units": lowest_reserve,
            "outcomes": outcome_receipts,
        })

    robust = counterexample is None
    return {
        "policy_sha256": _canonical_digest(policy),
        "policy_by_agent": policy,
        "robust_viable": robust,
        "failure_counterexample": counterexample,
        "world_receipts": receipts,
        "minimum_progress_units": min(row["minimum_service_progress_units"] for row in receipts),
        "sum_worst_case_progress_units": sum(row["minimum_service_progress_units"] for row in receipts),
        "worst_case_resource_debit_units": max(row["maximum_resource_debit_units"] for row in receipts),
    }


def _all_nonempty_subsets(values: list[str]) -> list[list[str]]:
    subsets = []
    for mask in range(1, 1 << len(values)):
        subsets.append([value for index, value in enumerate(values) if mask & (1 << index)])
    return subsets


def _maximum_safe_rectangles(
    agents: list[str],
    supported: dict[str, list[str]],
    safe_pairs: set[tuple[str, str]],
) -> tuple[int, list[dict[str, Any]]]:
    rectangles: list[dict[str, Any]] = []
    for left in _all_nonempty_subsets(supported[agents[0]]):
        for right in _all_nonempty_subsets(supported[agents[1]]):
            product_pairs = set(itertools.product(left, right))
            if product_pairs <= safe_pairs:
                rectangles.append({
                    agents[0]: left,
                    agents[1]: right,
                    "cardinality": len(product_pairs),
                })
    maximum = max((rectangle["cardinality"] for rectangle in rectangles), default=0)
    return maximum, [rectangle for rectangle in rectangles if rectangle["cardinality"] == maximum]


def _centralized_upper_bound(model: dict[str, Any]) -> dict[str, Any]:
    agents = model["agents"]
    worlds_report = []
    for world in model["worlds"]:
        candidates = []
        for pair in _ordered_pairs(agents, model["actions"]):
            outcomes = model["row_map"][(world["id"], pair)]
            if all(not _outcome_failure_reasons(outcome, model["budget"]) for outcome in outcomes):
                worst_progress = min(outcome["service_progress_units"] for outcome in outcomes)
                worst_debit = max(outcome["resource_debit_units"] for outcome in outcomes)
                candidates.append((worst_progress, -worst_debit, pair))
        _require(bool(candidates), f"centralized_oracle_no_safe_action:{world['id']}")
        best = max(candidates)
        worlds_report.append({
            "world_id": world["id"],
            "actions": dict(zip(agents, best[2])),
            "worst_case_progress_units": best[0],
            "worst_case_resource_debit_units": -best[1],
        })
    return {
        "minimum_progress_units": min(row["worst_case_progress_units"] for row in worlds_report),
        "sum_worst_case_progress_units": sum(row["worst_case_progress_units"] for row in worlds_report),
        "world_policy": worlds_report,
        "is_decentralized_policy": False,
    }


def math_product(values: Any) -> int:
    result = 1
    for value in values:
        result *= value
    return result


def synthesize_action_envelope(
    document: dict[str, Any],
    candidate_cap: int | None = None,
) -> dict[str, Any]:
    """Exhaustively synthesize local policy tables; a cap never becomes a negative proof."""
    model = _validate_manifest(document)
    agents = model["agents"]
    options_by_agent = []
    for agent in agents:
        observations = model["observations"][agent]
        options_by_agent.append(list(itertools.product(
            model["actions"][agent], repeat=len(observations)
        )))
    total = math_product(len(options) for options in options_by_agent)
    if candidate_cap is None:
        cap = total
    else:
        _require(isinstance(candidate_cap, int) and not isinstance(candidate_cap, bool)
                 and candidate_cap > 0, "candidate_cap_must_be_positive_integer")
        cap = candidate_cap

    viable_profiles: list[dict[str, Any]] = []
    rejected_profiles: list[dict[str, Any]] = []
    examined = 0
    for selections in itertools.product(*options_by_agent):
        if examined >= cap:
            break
        policy = {
            agent: dict(zip(model["observations"][agent], selections[index]))
            for index, agent in enumerate(agents)
        }
        result = verify_policy_profile(document, {"policy_by_agent": policy})
        examined += 1
        (viable_profiles if result["robust_viable"] else rejected_profiles).append(result)

    complete = examined == total
    report: dict[str, Any] = {
        "candidate_profile_count": total,
        "examined_profile_count": examined,
        "search_status": "COMPLETE" if complete else "UNKNOWN_CAP_EXHAUSTED",
        "search_complete": complete,
        "verified_robust_profiles": viable_profiles,
        "rejected_profiles_with_counterexamples": rejected_profiles,
    }
    if not complete:
        report["known_robust_witness_count"] = len(viable_profiles)
        return report

    supported = {
        agent: sorted({
            profile["policy_by_agent"][agent][model["observations"][agent][0]]
            for profile in viable_profiles
        })
        for agent in agents
    }
    safe_pairs = {
        tuple(profile["policy_by_agent"][agent][model["observations"][agent][0]]
              for agent in agents)
        for profile in viable_profiles
    }
    projected_product = set(itertools.product(*(supported[agent] for agent in agents)))
    unsafe_projected = sorted(projected_product - safe_pairs)
    max_rectangle, max_rectangles = _maximum_safe_rectangles(agents, supported, safe_pairs)

    if viable_profiles:
        best = max(
            viable_profiles,
            key=lambda row: (
                row["minimum_progress_units"],
                row["sum_worst_case_progress_units"],
                -row["worst_case_resource_debit_units"],
                row["policy_sha256"],
            ),
        )
        decentralized_best = {
            key: best[key]
            for key in (
                "policy_sha256",
                "policy_by_agent",
                "minimum_progress_units",
                "sum_worst_case_progress_units",
                "worst_case_resource_debit_units",
            )
        }
    else:
        decentralized_best = None

    fallback_policy = document.get("fallback_policy")
    fallback_report = (
        verify_policy_profile(document, {"policy_by_agent": fallback_policy})
        if fallback_policy is not None else None
    )
    centralized = _centralized_upper_bound(model)
    report.update({
        "viable_profile_count": len(viable_profiles),
        "supported_action_sets": supported,
        "safe_joint_action_pairs": [dict(zip(agents, pair)) for pair in sorted(safe_pairs)],
        "projected_cartesian_product_is_safe": not unsafe_projected,
        "unsafe_projected_pairs": [dict(zip(agents, pair)) for pair in unsafe_projected],
        "maximum_safe_rectangle_cardinality": max_rectangle,
        "maximum_safe_rectangles": max_rectangles,
        "decentralized_best": decentralized_best,
        "decentralized_best_minimum_progress_units": (
            decentralized_best["minimum_progress_units"] if decentralized_best else None
        ),
        "decentralized_best_sum_worst_case_progress_units": (
            decentralized_best["sum_worst_case_progress_units"] if decentralized_best else None
        ),
        "decentralized_best_worst_case_resource_debit_units": (
            decentralized_best["worst_case_resource_debit_units"] if decentralized_best else None
        ),
        "centralized_upper_bound": centralized,
        "centralized_upper_bound_minimum_progress_units": centralized["minimum_progress_units"],
        "centralized_upper_bound_sum_worst_case_progress_units": centralized["sum_worst_case_progress_units"],
        "fallback": (
            {
                "robust_viable": fallback_report["robust_viable"],
                "minimum_progress_units": fallback_report["minimum_progress_units"],
                "policy_sha256": fallback_report["policy_sha256"],
            } if fallback_report is not None else None
        ),
        "fallback_robust_viable": (
            fallback_report["robust_viable"] if fallback_report is not None else None
        ),
        "fallback_minimum_progress_units": (
            fallback_report["minimum_progress_units"] if fallback_report is not None else None
        ),
    })
    expected = document.get("expected", {})
    for field, expected_value in expected.items():
        _require(field in report, f"unknown_expected_field:{field}")
        _require(report[field] == expected_value,
                 f"known_answer_mismatch:{field}:got={report[field]}:expected={expected_value}")
    return report


def main() -> int:
    fixture = (
        Path(__file__).resolve().parents[1]
        / "fixtures"
        / "knowledge_conditioned_action_envelope_v0_1.json"
    )
    report = synthesize_action_envelope(json.loads(fixture.read_text(encoding="utf-8")))
    print(json.dumps(report, indent=2, sort_keys=True))
    print(
        "PASS: "
        f"{report['examined_profile_count']}/{report['candidate_profile_count']} "
        "local policy profiles exhaustively checked"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
