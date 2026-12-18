#!/usr/bin/env python3
"""Fail-closed structural preflight for typed EPANET simulation proposals.

This module does not execute EPANET, mutate a model, run a shell command,
access a network, or grant real-world control authority. It validates only
that a typed proposal is structurally bound to a declared model manifest.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


class ProposalRejected(ValueError):
    """Raised when a proposal violates the closed preflight contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ProposalRejected(message)


def _exact_keys(value: dict[str, Any], expected: set[str], label: str) -> None:
    actual = set(value)
    missing = expected - actual
    extra = actual - expected
    _require(not missing, f"{label}:missing_keys:{','.join(sorted(missing))}")
    _require(not extra, f"{label}:unknown_keys:{','.join(sorted(extra))}")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(char in "0123456789abcdef" for char in value)


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_model_manifest(model: dict[str, Any]) -> dict[str, Any]:
    _require(isinstance(model, dict), "model_manifest_not_object")
    _exact_keys(
        model,
        {
            "schema_version", "evidence_scope", "model_id", "inp_sha256",
            "epanet_engine", "unit_system", "inventory", "limits",
        },
        "model_manifest",
    )
    _require(
        model["schema_version"] == "topo_epanet_model_binding_fixture_v0_1",
        "unsupported_model_manifest_schema",
    )
    _require(
        model["evidence_scope"] == "synthetic_preflight_fixture_only",
        "model_fixture_scope_not_synthetic",
    )
    _require(isinstance(model["model_id"], str) and model["model_id"],
             "model_id_invalid")
    _require(_is_sha256(model["inp_sha256"]), "model_inp_sha256_invalid")
    _require(model["epanet_engine"] == "2.2", "unsupported_epanet_engine_version")
    _require(model["unit_system"] == "LPS", "unsupported_unit_system")

    inventory = model["inventory"]
    _require(isinstance(inventory, dict), "model_inventory_not_object")
    _exact_keys(inventory, {"junctions", "pumps", "valves"}, "model_inventory")
    for collection_name, values in inventory.items():
        _require(
            isinstance(values, list)
            and all(isinstance(item, str) and item for item in values)
            and len(values) == len(set(values)),
            f"model_inventory_invalid:{collection_name}",
        )

    limits = model["limits"]
    _require(isinstance(limits, dict), "model_limits_not_object")
    _exact_keys(
        limits,
        {"max_duration_seconds", "min_step_seconds", "max_step_seconds"},
        "model_limits",
    )
    for key, value in limits.items():
        _require(_is_int(value) and value > 0, f"model_limit_invalid:{key}")
    _require(
        limits["min_step_seconds"] <= limits["max_step_seconds"]
        <= limits["max_duration_seconds"],
        "model_limit_order_invalid",
    )
    return model


def _validate_simulation(simulation: Any, model: dict[str, Any]) -> None:
    _require(isinstance(simulation, dict), "simulation_not_object")
    _exact_keys(
        simulation,
        {
            "duration_seconds", "hydraulic_step_seconds",
            "report_step_seconds", "seed",
        },
        "simulation",
    )
    duration = simulation["duration_seconds"]
    hydraulic_step = simulation["hydraulic_step_seconds"]
    report_step = simulation["report_step_seconds"]
    seed = simulation["seed"]
    _require(_is_int(duration) and duration > 0, "simulation_duration_invalid")
    _require(_is_int(hydraulic_step) and hydraulic_step > 0,
             "hydraulic_step_invalid")
    _require(_is_int(report_step) and report_step > 0,
             "report_step_invalid")
    _require(_is_int(seed) and seed >= 0, "simulation_seed_invalid")

    limits = model["limits"]
    _require(duration <= limits["max_duration_seconds"],
             "simulation_duration_exceeds_model_limit")
    _require(
        limits["min_step_seconds"] <= hydraulic_step <= limits["max_step_seconds"],
        "hydraulic_step_outside_model_limits",
    )
    _require(
        limits["min_step_seconds"] <= report_step <= limits["max_step_seconds"],
        "report_step_outside_model_limits",
    )
    _require(duration % hydraulic_step == 0,
             "hydraulic_step_does_not_divide_duration")
    _require(duration % report_step == 0,
             "report_step_does_not_divide_duration")
    _require(report_step % hydraulic_step == 0,
             "report_step_not_multiple_of_hydraulic_step")


_OPERATION_KEYS = {
    "set_pump_status": {
        "operation_id", "kind", "target_id", "effective_time_seconds", "status",
    },
    "set_valve_status": {
        "operation_id", "kind", "target_id", "effective_time_seconds", "status",
    },
    "set_junction_demand_multiplier": {
        "operation_id", "kind", "target_id", "effective_time_seconds", "value", "unit",
    },
    "query_node_pressure_head": {
        "operation_id", "kind", "target_id", "effective_time_seconds", "unit",
    },
}

_TARGET_COLLECTION = {
    "set_pump_status": "pumps",
    "set_valve_status": "valves",
    "set_junction_demand_multiplier": "junctions",
    "query_node_pressure_head": "junctions",
}


def _validate_operation(
    operation: Any,
    model: dict[str, Any],
    duration: int,
) -> tuple[str, str, int]:
    _require(isinstance(operation, dict), "operation_not_object")
    kind = operation.get("kind")
    _require(kind in _OPERATION_KEYS, f"operation_kind_not_allowlisted:{kind}")
    _exact_keys(operation, _OPERATION_KEYS[kind], f"operation:{kind}")

    operation_id = operation["operation_id"]
    target_id = operation["target_id"]
    at_time = operation["effective_time_seconds"]
    _require(isinstance(operation_id, str) and operation_id,
             "operation_id_invalid")
    _require(isinstance(target_id, str) and target_id,
             "operation_target_invalid")
    _require(_is_int(at_time) and 0 <= at_time <= duration,
             f"operation_time_out_of_range:{operation_id}")

    collection = _TARGET_COLLECTION[kind]
    _require(
        target_id in model["inventory"][collection],
        f"target_not_in_pinned_model:{kind}:{target_id}",
    )

    if kind in {"set_pump_status", "set_valve_status"}:
        allowed = {"ON", "OFF"} if kind == "set_pump_status" else {"OPEN", "CLOSED"}
        _require(operation["status"] in allowed,
                 f"operation_status_invalid:{kind}:{operation['status']}")
    elif kind == "set_junction_demand_multiplier":
        value = operation["value"]
        _require(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            and 0.0 <= value <= 1.5,
            "demand_multiplier_out_of_range",
        )
        _require(operation["unit"] == "ratio", "demand_multiplier_unit_must_be_ratio")
    elif kind == "query_node_pressure_head":
        _require(operation["unit"] == "m",
                 "pressure_head_unit_must_be_meters")
    return operation_id, target_id, at_time


def validate_proposal(
    model_manifest: dict[str, Any],
    proposal: dict[str, Any],
) -> dict[str, Any]:
    """Return a structural-only receipt or reject; never executes operations."""
    model = validate_model_manifest(model_manifest)
    _require(isinstance(proposal, dict), "proposal_not_object")
    _exact_keys(
        proposal,
        {"schema_version", "proposal_id", "scope", "model_binding",
         "simulation", "operations"},
        "proposal",
    )
    _require(
        proposal["schema_version"] == "topo_epanet_simulation_proposal_v0_1",
        "unsupported_proposal_schema",
    )
    _require(isinstance(proposal["proposal_id"], str) and proposal["proposal_id"],
             "proposal_id_invalid")
    _require(
        proposal["scope"] == "sandbox_simulation_only",
        "scope_must_be_sandbox_simulation_only",
    )

    binding = proposal["model_binding"]
    _require(isinstance(binding, dict), "model_binding_not_object")
    _exact_keys(
        binding,
        {"model_id", "inp_sha256", "epanet_engine", "unit_system"},
        "model_binding",
    )
    expected_binding = {
        "model_id": model["model_id"],
        "inp_sha256": model["inp_sha256"],
        "epanet_engine": model["epanet_engine"],
        "unit_system": model["unit_system"],
    }
    _require(binding == expected_binding, "proposal_model_binding_mismatch")

    _validate_simulation(proposal["simulation"], model)
    duration = proposal["simulation"]["duration_seconds"]
    operations = proposal["operations"]
    _require(isinstance(operations, list) and operations,
             "operations_must_be_nonempty_list")

    operation_ids: set[str] = set()
    previous_time = -1
    target_writes: set[tuple[str, str, int]] = set()
    operation_kinds: list[str] = []
    for operation in operations:
        operation_id, target_id, at_time = _validate_operation(
            operation, model, duration
        )
        _require(operation_id not in operation_ids,
                 f"duplicate_operation_id:{operation_id}")
        operation_ids.add(operation_id)
        _require(at_time >= previous_time,
                 f"operation_time_out_of_order:{operation_id}")
        previous_time = at_time
        kind = operation["kind"]
        operation_kinds.append(kind)
        if kind != "query_node_pressure_head":
            write_key = (kind, target_id, at_time)
            _require(write_key not in target_writes,
                     f"duplicate_target_write:{kind}:{target_id}:{at_time}")
            target_writes.add(write_key)

    # The receipt is deliberately a preflight receipt only. No EPANET run occurred.
    return {
        "receipt_schema": "topo_epanet_structural_preflight_receipt_v0_1",
        "preflight_status": "STRUCTURALLY_VALID",
        "execution_status": "NOT_EXECUTED",
        "authority_scope": "SANDBOX_SIMULATION_ONLY",
        "model_id": model["model_id"],
        "inp_sha256": model["inp_sha256"],
        "model_manifest_sha256": canonical_sha256(model),
        "proposal_id": proposal["proposal_id"],
        "proposal_sha256": canonical_sha256(proposal),
        "validated_operation_count": len(operations),
        "operation_kinds": operation_kinds,
        "physical_actuation_authorized": False,
        "hydraulic_safety_verified": False,
    }


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    model_path = root / "fixtures" / "epanet_model_binding_preflight_v0_1.json"
    proposal_path = root / "fixtures" / "epanet_simulation_proposal_preflight_v0_1.json"
    model = json.loads(model_path.read_text(encoding="utf-8"))
    proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
    receipt = validate_proposal(model, proposal)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    print("PASS: structural preflight only; simulation NOT_EXECUTED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
