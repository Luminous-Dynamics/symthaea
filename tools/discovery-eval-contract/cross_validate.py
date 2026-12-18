"""Cross-artifact invariants for discovery episode manifests and run receipts."""

from __future__ import annotations

from hashlib import sha256
from typing import Any


_ENVIRONMENT_KEYS = (
    "platform",
    "architecture",
    "dependency_manifest_sha256",
    "toolchain_lock_sha256",
)


def validate_pair(
    episode: dict[str, Any],
    receipt: dict[str, Any],
    episode_bytes: bytes,
    expected_head: str | None = None,
) -> list[str]:
    """Validate invariants spanning one exact episode manifest and one receipt.

    JSON Schema validation should run first. This layer intentionally does not
    prove authenticity, authority, verifier independence, or scientific truth.
    """
    errors: list[str] = []

    expected_manifest_digest = sha256(episode_bytes).hexdigest()
    actual_manifest_digest = receipt.get("episode_manifest_sha256")
    if actual_manifest_digest != expected_manifest_digest:
        errors.append(
            "receipt.episode_manifest_sha256 does not match the exact episode manifest bytes"
        )

    if expected_head is not None and receipt.get("exact_head") != expected_head:
        errors.append("receipt.exact_head does not match --expected-head")

    repeat_limit = episode.get("repeat_protocol", {}).get("planned_trials")
    repeat_index = receipt.get("trial", {}).get("repeat_index")
    if isinstance(repeat_limit, int) and isinstance(repeat_index, int):
        if repeat_index < 1 or repeat_index > repeat_limit:
            errors.append(
                "receipt.trial.repeat_index is outside episode.repeat_protocol.planned_trials"
            )

    declared_environment = episode.get("execution_contract", {}).get("environment", {})
    observed_environment = receipt.get("environment", {})
    for key in _ENVIRONMENT_KEYS:
        if key in declared_environment and declared_environment.get(key) != observed_environment.get(key):
            errors.append(f"receipt.environment.{key} differs from the episode contract")

    for key in ("container_image_sha256", "hardware_profile"):
        if key in declared_environment and declared_environment.get(key) != observed_environment.get(key):
            errors.append(f"receipt.environment.{key} differs from the episode contract")

    declared_budget = episode.get("execution_contract", {}).get("budget", {})
    observed_costs = receipt.get("cost_ledger", {})
    budget_cost_pairs = {
        "wall_time_seconds": ("wall_seconds", "seconds"),
        "compute_seconds": ("compute_seconds", "seconds"),
        "tool_calls": ("tool_calls", "calls"),
        "experiment_count": ("experiments", "experiments"),
        "tokens": ("model_tokens", "tokens"),
        "api_cost_usd": ("api_cost_usd", "USD"),
    }
    for budget_key, (cost_key, expected_unit) in budget_cost_pairs.items():
        if budget_key not in declared_budget:
            continue
        metric = observed_costs.get(cost_key, {})
        if metric.get("status") in ("measured", "estimated"):
            if metric.get("unit") != expected_unit:
                errors.append(f"receipt.cost_ledger.{cost_key}.unit must be {expected_unit!r}")
            if metric.get("value", 0) > declared_budget[budget_key]:
                errors.append(f"receipt.cost_ledger.{cost_key} exceeds the declared episode budget")

    execution_status = receipt.get("execution", {}).get("status")
    disposition = receipt.get("terminal_disposition")
    required_dispositions = {
        "not_run": "NOT_RUN",
        "timeout": "TIMEOUT",
        "unavailable": "UNAVAILABLE",
    }
    expected_disposition = required_dispositions.get(execution_status)
    if expected_disposition is not None and disposition != expected_disposition:
        errors.append(
            f"execution.status={execution_status!r} requires terminal_disposition={expected_disposition!r}"
        )
    reverse_statuses = {
        "NOT_RUN": "not_run",
        "TIMEOUT": "timeout",
        "UNAVAILABLE": "unavailable",
    }
    expected_status = reverse_statuses.get(disposition)
    if expected_status is not None and execution_status != expected_status:
        errors.append(
            f"terminal_disposition={disposition!r} requires execution.status={expected_status!r}"
        )

    artifacts = receipt.get("artifacts", [])
    artifact_ids = [item.get("artifact_id") for item in artifacts if isinstance(item, dict)]
    known_artifact_ids = set(artifact_ids)
    if len(artifact_ids) != len(known_artifact_ids):
        errors.append("receipt.artifacts contains duplicate artifact_id values")

    for index, gate in enumerate(receipt.get("gate_results", [])):
        for artifact_id in gate.get("evidence_artifact_ids", []):
            if artifact_id not in known_artifact_ids:
                errors.append(
                    f"receipt.gate_results[{index}] references unknown artifact_id {artifact_id!r}"
                )

    for index, relation in enumerate(receipt.get("claim_relations", [])):
        evidence_ids = relation.get("evidence_artifact_ids", [])
        for artifact_id in evidence_ids:
            if artifact_id not in known_artifact_ids:
                errors.append(
                    f"receipt.claim_relations[{index}] references unknown artifact_id {artifact_id!r}"
                )
        if relation.get("relation") in ("SUPPORTS", "REFUTES") and not evidence_ids:
            errors.append(
                f"receipt.claim_relations[{index}] marks a claim {relation.get('relation')} without evidence"
            )

    if disposition == "PASS":
        gate_results = receipt.get("gate_results", [])
        if execution_status != "completed":
            errors.append("PASS requires execution.status=completed")
        if not gate_results:
            errors.append("PASS requires at least one declared gate result")
        elif any(gate.get("outcome") != "PASS" for gate in gate_results):
            errors.append("PASS is inconsistent with a non-PASS gate result")
        replay_status = receipt.get("independent_replay", {}).get("status")
        if replay_status not in ("passed", "not_eligible"):
            errors.append("PASS requires independent replay to be passed or explicitly not_eligible")
        adjudication_status = receipt.get("scientific_adjudication", {}).get("status")
        if adjudication_status not in ("accepted", "not_applicable"):
            errors.append("PASS requires scientific adjudication accepted or explicitly not_applicable")

    replay = receipt.get("independent_replay", {})
    if replay.get("status") == "passed":
        replay_digest = replay.get("replay_artifact_sha256")
        replay_implementation = replay.get("implementation_sha256")
        if not replay_digest or not replay_implementation:
            errors.append("passed independent replay requires implementation and artifact digests")
        elif not any(
            item.get("role") == "replay" and item.get("sha256") == replay_digest
            for item in artifacts
            if isinstance(item, dict)
        ):
            errors.append("passed independent replay digest is not bound to a replay artifact")

    expected_rubric = episode.get("evaluator_commitment", {}).get("adjudication_rubric_sha256")
    actual_rubric = receipt.get("scientific_adjudication", {}).get("rubric_sha256")
    if expected_rubric is not None and actual_rubric != expected_rubric:
        errors.append(
            "receipt.scientific_adjudication.rubric_sha256 differs from the episode commitment"
        )

    return sorted(set(errors))
