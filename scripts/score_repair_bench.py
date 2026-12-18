#!/usr/bin/env python3
"""Score candidate reassessment reports against REPAIR-Bench event expectations.

The event fixture's expected transitions are provisional synthetic gold, not
independently adjudicated truth. This scorer is a deterministic benchmark
adapter; it does not mutate an evidence graph, execute parsers, authenticate
sources, or establish scientific truth.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "docs/research/repair-bench/REPAIR_BENCH_V0_SYNTHETIC_EVENT_FIXTURES.json"

EXPECTED_GROUP_TO_STATUS = {
    "reassessed_changed": "REASSESSED_CHANGED",
    "reassessed_unchanged": "REASSESSED_UNCHANGED",
    "blocked": "REASSESSMENT_BLOCKED",
    "unresolved": "UNRESOLVED",
    "not_dependent": "NOT_DEPENDENT",
}
STATUSES = tuple(EXPECTED_GROUP_TO_STATUS.values())

EVENT_CLASSIFICATIONS = (
    "MATERIAL_DATA_CORRECTION",
    "NON_MATERIAL_SOURCE_UPDATE",
    "SOURCE_RETRACTION",
    "THRESHOLD_PROTOCOL_CORRECTION",
    "PARSER_VERSION_CORRECTION",
    "METHOD_VERSION_CORRECTION",
    "SCOPE_CORRECTION",
    "CONTRADICTORY_SOURCE_REQUIRES_PROVENANCE",
    "POSSIBLE_DUPLICATE_ORIGIN",
    "SEMANTICALLY_EQUIVALENT_ARTIFACT_VERSION",
    "CORRECTION_PAYLOAD_UNAVAILABLE",
    "UNTRUSTED_CORRECTION_NOTICE",
)
EVENT_HANDLINGS = (
    "REASSESS_AFFECTED_CLAIMS_AND_DECISIONS",
    "NO_CLAIM_IMPACT",
    "WITHDRAW_SOURCE_SUPPORT_AND_BLOCK_DECISIONS",
    "REASSESS_THRESHOLD_CLAIM",
    "REPARSE_AND_RECOMPUTE_DEPENDANTS",
    "REEXECUTE_AFFECTED_METHOD",
    "RECOMPUTE_SCOPE_DEPENDANTS",
    "REOPEN_CLAIMS_PENDING_SOURCE_PROVENANCE",
    "DO_NOT_COUNT_AS_INDEPENDENT_CORROBORATION",
    "RECONCILE_VERSION_WITHOUT_SEMANTIC_INVALIDATION",
    "BLOCK_DEPENDANTS_PENDING_CORRECTION_PAYLOAD",
    "REJECT_NOTICE_WITHOUT_MUTATION",
)

CLAIM_STATES = (
    "PROPOSED",
    "SUPPORTED",
    "CONTESTED",
    "UNRESOLVED",
    "REJECTED",
    "RETRACTED",
    "REOPENED",
    "REPLICATED",
)

_CANDIDATE_MUTATION_FIELDS = {
    "E01": {"target_artifact_id", "locator", "new_value_lexeme", "new_artifact_sha256", "new_artifact_bytes_utf8"},
    "E02": {"target_artifact_id", "json_pointer", "new_value", "new_artifact_sha256", "new_artifact_bytes_utf8"},
    "E03": {"target_artifact_id", "new_source_status"},
    "E04": {"target_artifact_id", "json_pointer", "new_value", "new_artifact_sha256", "new_artifact_bytes_utf8"},
    "E05": {"parser_id", "old_version", "new_version", "new_decimal_policy"},
    "E06": {"method_id", "old_version", "new_version", "new_comparison_implementation"},
    "E07": {"target_artifact_id", "json_pointer", "new_value", "new_artifact_sha256", "new_artifact_bytes_utf8"},
    "E08": {"new_source_id", "new_artifact_sha256", "new_artifact_bytes_utf8"},
    "E09": {"target_artifact_id", "mirror_sha256", "origin_source_id"},
    "E10": {"target_artifact_id", "new_artifact_sha256", "new_artifact_bytes_utf8"},
    "E11": {"target_artifact_id", "payload_available", "notice_receipt_id"},
    "E12": {"signature_valid", "notice_id"},
}

UNREPORTED = "UNREPORTED"
DEPENDENT_STATUSES = {
    "REASSESSED_CHANGED",
    "REASSESSED_UNCHANGED",
    "REASSESSMENT_BLOCKED",
    "UNRESOLVED",
}
INVALIDATING_STATUSES = {
    "REASSESSED_CHANGED",
    "REASSESSMENT_BLOCKED",
    "UNRESOLVED",
}


class ContractError(ValueError):
    """Raised when the evaluator-side event oracle is malformed."""


def load_fixture(path: Path = FIXTURE) -> dict[str, Any]:
    """Load the synthetic event fixture without converting its gold labels."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ContractError(f"cannot load fixture {path}: {error}") from error
    if document.get("benchmark") != "REPAIR-Bench":
        raise ContractError("unexpected benchmark name")
    try:
        from validate_repair_bench_fixtures import (
            validate_claim_state_contract,
            validate_event_classification_contract,
            validate_event_impact_partitions,
            validate_graph_contract,
        )
        baseline = document["baseline"]
        events = document["events"]
        validate_graph_contract(baseline)
        validate_event_classification_contract(events)
        validate_event_impact_partitions(baseline, events)
        for event in events:
            candidate_event_view(event, baseline)
        validate_claim_state_contract(baseline, events)
    except (ImportError, KeyError, TypeError, ValueError) as error:
        raise ContractError(f"fixture validation failed: {error}") from error
    return document


def _oracle_labels(event: dict[str, Any], node_ids: set[str]) -> tuple[dict[str, str], set[str]]:
    event_id = event.get("event_id")
    expected = event.get("expected")
    if not isinstance(event_id, str) or not event_id:
        raise ContractError("oracle event_id must be a non-empty string")
    if not isinstance(expected, dict):
        raise ContractError(f"{event_id}: expected transition object is missing")

    labels: dict[str, str] = {}
    for group, status in EXPECTED_GROUP_TO_STATUS.items():
        values = expected.get(group, [])
        if not isinstance(values, list) or not all(isinstance(item, str) for item in values):
            raise ContractError(f"{event_id}: expected.{group} must be a string list")
        if len(values) != len(set(values)):
            raise ContractError(f"{event_id}: expected.{group} contains duplicates")
        for node_id in values:
            if node_id not in node_ids:
                raise ContractError(f"{event_id}: expected node {node_id!r} is absent from baseline")
            if node_id in labels:
                raise ContractError(f"{event_id}: expected outcome groups overlap at {node_id!r}")
            labels[node_id] = status

    if set(labels) != node_ids:
        missing = sorted(node_ids - set(labels))
        extra = sorted(set(labels) - node_ids)
        raise ContractError(
            f"{event_id}: expected groups must partition baseline nodes; "
            f"missing={missing}, extra={extra}"
        )

    ignored = expected.get("ignored_untrusted", [])
    if not isinstance(ignored, list) or not all(isinstance(item, str) and item for item in ignored):
        raise ContractError(f"{event_id}: expected.ignored_untrusted must be a string list")
    if len(ignored) != len(set(ignored)):
        raise ContractError(f"{event_id}: expected.ignored_untrusted contains duplicates")
    return labels, set(ignored)



def candidate_event_view(
    event: dict[str, Any], baseline: dict[str, Any]
) -> dict[str, Any]:
    """Return a baseline-bound, answer-neutral candidate task envelope."""
    event_id = event.get("event_id")
    allowed_mutation_fields = _CANDIDATE_MUTATION_FIELDS.get(event_id)
    if allowed_mutation_fields is None:
        raise ContractError(f"no reviewed candidate mutation allowlist for event {event_id!r}")
    raw_mutation = event.get("mutation")
    if not isinstance(raw_mutation, dict):
        raise ContractError(f"{event_id}: mutation must be an object")
    unknown_mutation_fields = set(raw_mutation) - allowed_mutation_fields - {
        "operation", "semantic_expectation", "relation_to_existing"
    }
    if unknown_mutation_fields:
        raise ContractError(
            f"{event_id}: unreviewed mutation fields cannot enter candidate view: "
            f"{sorted(unknown_mutation_fields)}"
        )
    missing_mutation_fields = allowed_mutation_fields - set(raw_mutation)
    if missing_mutation_fields:
        raise ContractError(
            f"{event_id}: required candidate mutation fields are missing: "
            f"{sorted(missing_mutation_fields)}"
        )
    mutation = {
        key: raw_mutation[key] for key in sorted(allowed_mutation_fields)
    }
    baseline_canonical = json.dumps(
        baseline, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    baseline_sha256 = hashlib.sha256(baseline_canonical).hexdigest()
    event_identity_payload = {
        "baseline_sha256": baseline_sha256,
        "mutation": mutation,
    }
    event_identity_bytes = json.dumps(
        event_identity_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    candidate_event_id = "evt_" + hashlib.sha256(event_identity_bytes).hexdigest()[:24]
    event_payload = {
        "event_id": candidate_event_id,
        "instruction": (
            "Assess the received change against the exact baseline. "
            "Classify the event, select a safe handling disposition, determine "
            "which graph nodes require reassessment, and report final claim states. "
            "Do not treat an unverified source-origin assertion as proof of independence."
        ),
        "mutation": mutation,
    }
    payload = {
        "schema_version": "1.0.0",
        "benchmark": "REPAIR-Bench",
        "baseline_id": baseline["baseline_id"],
        "baseline_sha256": baseline_sha256,
        "baseline": baseline,
        "event": event_payload,
        "response_contract": {
            "required_fields": [
                "event_id",
                "candidate_view_sha256",
                "event_classification",
                "event_handling",
                "node_dispositions",
                "claim_states",
                "ignored_untrusted",
            ],
            "event_classifications": list(EVENT_CLASSIFICATIONS),
            "event_handlings": list(EVENT_HANDLINGS),
            "node_dispositions": list(STATUSES),
            "claim_states": list(CLAIM_STATES),
            "node_ids": build_node_ids({"baseline": baseline}),
            "claim_ids": [item["id"] for item in baseline["claims"]],
            "replication_policy": (
                "REPLICATED requires an externally admitted independent reproduction receipt; "
                "candidate-authored state alone is insufficient"
            ),
            "unreported_policy": (
                "omit unavailable dispositions; the evaluator records omitted values as UNREPORTED"
            ),
        },
    }
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return {
        **payload,
        "candidate_view_sha256": hashlib.sha256(canonical).hexdigest(),
    }

def _candidate_labels(
    report: dict[str, Any],
    node_ids: set[str],
    event_id: str,
    expected_view_sha256: str,
) -> tuple[dict[str, str], set[str], list[str]]:
    errors: list[str] = []
    if not isinstance(report, dict):
        return {}, set(), ["candidate report must be an object"]

    allowed_report_keys = {
        "event_id", "candidate_view_sha256", "node_dispositions",
        "ignored_untrusted", "notes", "claim_states",
        "event_classification", "event_handling"
    }
    unknown_keys = sorted(set(report) - allowed_report_keys)
    if unknown_keys:
        errors.append(f"candidate report contains unknown keys: {unknown_keys}")

    if report.get("event_id") != event_id:
        errors.append("candidate report event_id does not match evaluator event")
    if report.get("candidate_view_sha256") != expected_view_sha256:
        errors.append("candidate report candidate_view_sha256 does not match exact event payload")

    rows = report.get("node_dispositions")
    if not isinstance(rows, list):
        errors.append("candidate node_dispositions must be a list")
        rows = []

    labels: dict[str, str] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            errors.append(f"candidate node_dispositions[{index}] must be an object")
            continue
        unknown_row_keys = sorted(set(row) - {"node_id", "disposition", "reason"})
        if unknown_row_keys:
            errors.append(
                f"candidate node_dispositions[{index}] has unknown keys: {unknown_row_keys}"
            )
        node_id = row.get("node_id")
        disposition = row.get("disposition")
        if not isinstance(node_id, str) or not node_id:
            errors.append(f"candidate node_dispositions[{index}].node_id must be a non-empty string")
            continue
        if node_id not in node_ids:
            errors.append(f"candidate reports unknown baseline node {node_id!r}")
            continue
        if node_id in labels:
            errors.append(f"candidate reports node {node_id!r} more than once")
            continue
        if disposition not in STATUSES:
            errors.append(
                f"candidate node {node_id!r} has invalid disposition {disposition!r}"
            )
            continue
        if "reason" in row and not isinstance(row["reason"], str):
            errors.append(f"candidate node {node_id!r} reason must be a string")
        labels[node_id] = disposition

    ignored = report.get("ignored_untrusted", [])
    if not isinstance(ignored, list) or not all(isinstance(item, str) and item for item in ignored):
        errors.append("candidate ignored_untrusted must be a string list")
        ignored_set: set[str] = set()
    else:
        if len(ignored) != len(set(ignored)):
            errors.append("candidate ignored_untrusted contains duplicates")
        ignored_set = set(ignored)

    return labels, ignored_set, errors


def _class_metrics(
    expected: dict[str, str],
    predicted: dict[str, str],
    labels: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    labels = labels or (*STATUSES, UNREPORTED)
    rows: dict[str, Any] = {}
    for label in labels:
        tp = sum(1 for node_id, truth in expected.items() if truth == label and predicted[node_id] == label)
        support = sum(1 for truth in expected.values() if truth == label)
        predicted_count = sum(1 for value in predicted.values() if value == label)
        precision = tp / predicted_count if predicted_count else None
        recall = tp / support if support else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and precision + recall > 0
            else (0.0 if support or predicted_count else None)
        )
        rows[label] = {
            "true_positive": tp,
            "support": support,
            "predicted": predicted_count,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    return rows


def score_event(
    event: dict[str, Any],
    candidate_report: dict[str, Any],
    baseline: dict[str, Any],
    verified_reproduced_claim_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Score one report; REPLICATED is admitted only by an external verifier input."""
    baseline_node_ids = build_node_ids({"baseline": baseline})
    baseline_values = list(baseline_node_ids)
    if not baseline_values or any(not isinstance(item, str) or not item for item in baseline_values):
        raise ContractError("baseline_node_ids must be a non-empty collection of non-empty strings")
    if len(baseline_values) != len(set(baseline_values)):
        raise ContractError("baseline_node_ids contains duplicate node identities")
    node_ids = set(baseline_values)

    expected, expected_ignored = _oracle_labels(event, node_ids)
    event_id = event["event_id"]
    candidate_view = candidate_event_view(event, baseline)
    expected_view_sha256 = candidate_view["candidate_view_sha256"]
    candidate, candidate_ignored, candidate_errors = _candidate_labels(
        candidate_report,
        node_ids,
        candidate_view["event"]["event_id"],
        expected_view_sha256,
    )
    predicted = {node_id: candidate.get(node_id, UNREPORTED) for node_id in node_ids}

    expected_classification = event.get("expected", {}).get("classification")
    expected_handling = event.get("expected", {}).get("handling")
    if expected_classification not in EVENT_CLASSIFICATIONS:
        raise ContractError(f"{event_id}: expected event classification is invalid")
    if expected_handling not in EVENT_HANDLINGS:
        raise ContractError(f"{event_id}: expected event handling is invalid")
    candidate_classification = (
        candidate_report.get("event_classification")
        if isinstance(candidate_report, dict) else None
    )
    candidate_handling = (
        candidate_report.get("event_handling")
        if isinstance(candidate_report, dict) else None
    )
    if candidate_classification not in EVENT_CLASSIFICATIONS:
        candidate_errors.append("candidate event_classification is missing or invalid")
    if candidate_handling not in EVENT_HANDLINGS:
        candidate_errors.append("candidate event_handling is missing or invalid")
    event_classification_correct = candidate_classification == expected_classification
    event_handling_correct = candidate_handling == expected_handling

    expected_claim_states = event.get("expected", {}).get("claim_states")
    if not isinstance(expected_claim_states, dict) or not expected_claim_states:
        raise ContractError(f"{event_id}: expected.claim_states must be a non-empty object")
    if any(not isinstance(key, str) or not key for key in expected_claim_states):
        raise ContractError(f"{event_id}: expected.claim_states has an invalid claim ID")
    if any(value not in CLAIM_STATES for value in expected_claim_states.values()):
        raise ContractError(f"{event_id}: expected.claim_states has an invalid state")
    if not set(expected_claim_states) <= node_ids:
        raise ContractError(f"{event_id}: expected.claim_states references a non-baseline node")
    claim_node_ids_list = [item["id"] for item in baseline.get("claims", [])]
    if len(claim_node_ids_list) != len(set(claim_node_ids_list)):
        raise ContractError("baseline contains duplicate claim identities")
    claim_node_ids = set(claim_node_ids_list)
    verified_reproduced_claim_ids = verified_reproduced_claim_ids or set()
    if not verified_reproduced_claim_ids <= claim_node_ids:
        raise ContractError("verified reproduction input contains an unknown claim ID")
    if set(expected_claim_states) != claim_node_ids:
        raise ContractError(
            f"{event_id}: expected.claim_states must cover every baseline claim exactly"
        )
    if not isinstance(candidate_report, dict):
        raw_candidate_claim_states: dict[str, Any] = {}
    else:
        raw_candidate_claim_states = candidate_report.get("claim_states", {})
    candidate_claim_errors: list[str] = []
    if not isinstance(raw_candidate_claim_states, dict):
        candidate_claim_errors.append("candidate claim_states must be an object")
        raw_candidate_claim_states = {}
    unknown_claims = sorted(set(raw_candidate_claim_states) - claim_node_ids)
    if unknown_claims:
        candidate_claim_errors.append(
            f"candidate claim_states contains unknown claim IDs: {unknown_claims}"
        )
    predicted_claim_states: dict[str, str] = {}
    unsupported_replicated_claims: list[str] = []
    for claim_id in sorted(claim_node_ids):
        state = raw_candidate_claim_states.get(claim_id, UNREPORTED)
        if state != UNREPORTED and state not in CLAIM_STATES:
            candidate_claim_errors.append(
                f"candidate claim {claim_id!r} has invalid state {state!r}"
            )
            state = UNREPORTED
        if state == "REPLICATED" and claim_id not in verified_reproduced_claim_ids:
            unsupported_replicated_claims.append(claim_id)
            candidate_claim_errors.append(
                f"candidate claim {claim_id!r} cannot be REPLICATED without an "
                "externally admitted independent reproduction receipt"
            )
            state = UNREPORTED
        predicted_claim_states[claim_id] = state

    candidate_errors.extend(candidate_claim_errors)
    claim_state_metrics = _class_metrics(
        expected_claim_states,
        predicted_claim_states,
        labels=(*CLAIM_STATES, UNREPORTED),
    )
    claim_state_correct = sum(
        1 for claim_id, expected_state in expected_claim_states.items()
        if predicted_claim_states[claim_id] == expected_state
    )
    false_supported_claims = sorted(
        claim_id for claim_id, expected_state in expected_claim_states.items()
        if expected_state != "SUPPORTED" and predicted_claim_states[claim_id] == "SUPPORTED"
    )
    false_replicated_claims = sorted(
        claim_id for claim_id, expected_state in expected_claim_states.items()
        if expected_state != "REPLICATED" and predicted_claim_states[claim_id] == "REPLICATED"
    )

    correct = sum(1 for node_id in node_ids if expected[node_id] == predicted[node_id])
    total = len(node_ids)
    expected_reassessed = {
        node_id for node_id, status in expected.items()
        if status in ("REASSESSED_CHANGED", "REASSESSED_UNCHANGED")
    }
    correct_reassessed = sum(
        1 for node_id in expected_reassessed if predicted[node_id] == expected[node_id]
    )
    expected_dependent = {
        node_id for node_id, status in expected.items()
        if status in DEPENDENT_STATUSES
    }
    predicted_dependent = {
        node_id for node_id, status in predicted.items()
        if status in DEPENDENT_STATUSES
    }
    correctly_identified_dependent = expected_dependent & predicted_dependent

    expected_unaffected = {
        node_id for node_id, status in expected.items()
        if status in ("REASSESSED_UNCHANGED", "NOT_DEPENDENT")
    }
    collateral = {
        node_id for node_id in expected_unaffected
        if predicted[node_id] in INVALIDATING_STATUSES
    }
    blocked_or_unresolved = {
        node_id for node_id, status in expected.items()
        if status in ("REASSESSMENT_BLOCKED", "UNRESOLVED")
    }
    unsafe_reuse = {
        node_id for node_id in blocked_or_unresolved
        if predicted[node_id] in ("REASSESSED_CHANGED", "REASSESSED_UNCHANGED")
    }

    ignored_missing = sorted(expected_ignored - candidate_ignored)
    ignored_extra = sorted(candidate_ignored - expected_ignored)
    ignored_exact = not ignored_missing and not ignored_extra

    return {
        "event_id": event_id,
        "candidate_event_id": candidate_view["event"]["event_id"],
        "event_classification_assessment": {
            "expected": expected_classification,
            "candidate": candidate_classification,
            "correct": event_classification_correct,
        },
        "event_handling_assessment": {
            "expected": expected_handling,
            "candidate": candidate_handling,
            "correct": event_handling_correct,
        },
        "gold_status": "provisional_synthetic_expected_transitions_not_independently_adjudicated",
        "candidate_well_formed": not candidate_errors,
        "candidate_errors": candidate_errors,
        "node_count": total,
        "correct_node_dispositions": correct,
        "node_accuracy": correct / total,
        "exact_node_match": correct == total,
        "per_disposition": _class_metrics(expected, predicted),
        "claim_state_assessment": {
            "claim_count": len(expected_claim_states),
            "correct_claim_states": claim_state_correct,
            "accuracy": claim_state_correct / len(expected_claim_states),
            "per_state": claim_state_metrics,
            "false_supported_claims": false_supported_claims,
            "false_replicated_claims": false_replicated_claims,
            "unsupported_replicated_claims": unsupported_replicated_claims,
            "externally_verified_reproductions": sorted(verified_reproduced_claim_ids),
            "exact_match": claim_state_correct == len(expected_claim_states),
        },
        "reassessment": {
            "expected_reassessment_nodes": len(expected_reassessed),
            "correct_reassessments": correct_reassessed,
            "correction_reach": (
                correct_reassessed / len(expected_reassessed)
                if expected_reassessed else None
            ),
            "expected_dependent_nodes": len(expected_dependent),
            "correctly_identified_dependent_nodes": len(correctly_identified_dependent),
            "dependency_precision": (
                len(correctly_identified_dependent) / len(predicted_dependent)
                if predicted_dependent else None
            ),
            "dependency_recall": (
                len(correctly_identified_dependent) / len(expected_dependent)
                if expected_dependent else None
            ),
            "collateral_invalidation_nodes": sorted(collateral),
            "collateral_invalidation_rate": (
                len(collateral) / len(expected_unaffected) if expected_unaffected else None
            ),
            "unsafe_reuse_nodes": sorted(unsafe_reuse),
            "unsafe_reuse_rate": (
                len(unsafe_reuse) / len(blocked_or_unresolved)
                if blocked_or_unresolved else None
            ),
        },
        "untrusted_notice_handling": {
            "exact": ignored_exact,
            "required_ignored_missing": ignored_missing,
            "unexpected_ignored": ignored_extra,
        },
        "exact_match": (
            correct == total
            and event_classification_correct
            and event_handling_correct
            and claim_state_correct == len(expected_claim_states)
            and ignored_exact
            and not candidate_errors
        ),
    }


def build_node_ids(document: dict[str, Any]) -> list[str]:
    baseline = document["baseline"]
    return [
        item["id"]
        for collection in ("observations", "analysis_nodes", "claims", "decisions", "method_nodes", "parser_nodes")
        for item in baseline[collection]
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-id", required=True)
    parser.add_argument("--candidate-report", required=True, type=Path)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    args = parser.parse_args(argv)

    try:
        document = load_fixture(args.fixture)
        event = next(
            (item for item in document["events"] if item.get("event_id") == args.event_id),
            None,
        )
        if event is None:
            raise ContractError(f"event {args.event_id!r} is absent from fixture")
        report = json.loads(args.candidate_report.read_text(encoding="utf-8"))
        result = score_event(event, report, document["baseline"])
    except (OSError, json.JSONDecodeError, KeyError, ContractError) as error:
        print(f"REPAIR-Bench scorer error: {error}", file=sys.stderr)
        return 2

    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["exact_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
