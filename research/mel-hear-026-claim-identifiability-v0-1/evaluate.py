#!/usr/bin/env python3
"""Finite-class musical claim identifiability evaluator, MEL-HEAR-026 v0.1.

A certificate is conditional on an explicitly declared finite model class and
compatibility rule. It is not a proof that the candidate class exhausts all
physically possible explanations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

CASE_SCHEMA = "mel-hear-026-identifiability-case-v0.1"
CERT_SCHEMA = "mel-hear-026-identifiability-certificate-v0.1"
RUN_SCHEMA = "mel-hear-026-identifiability-run-v0.1"
REPORT_SCHEMA = "mel-hear-026-identifiability-report-v0.1"
DISPOSITIONS = {
    "identified_within_declared_class",
    "non_identified_within_declared_class",
    "non_identified_within_candidate_set",
    "unresolved_in_candidate_set",
    "not_estimable",
}


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value: object) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def valid_sha(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _exact_keys(obj: object, required: set[str], where: str) -> dict[str, Any]:
    if not isinstance(obj, dict) or set(obj) != required:
        raise ValueError(f"{where} must have exactly fields {sorted(required)}")
    return obj


def validate_case(case: dict[str, Any]) -> None:
    _exact_keys(case, {"schema_version", "case_id", "observation", "model_class", "queries", "hypotheses"}, "case")
    if case["schema_version"] != CASE_SCHEMA:
        raise ValueError("unsupported case schema")
    if not isinstance(case["case_id"], str) or not case["case_id"]:
        raise ValueError("invalid case_id")
    obs = _exact_keys(case["observation"], {"audio_sha256", "sample_clock_sha256"}, "observation")
    if not all(valid_sha(obs[k]) for k in obs):
        raise ValueError("invalid observation digest")
    model = _exact_keys(case["model_class"], {"model_class_id", "model_class_sha256", "exhaustive", "scope", "completeness_attestation_sha256", "compatibility"}, "model_class")
    if not isinstance(model["model_class_id"], str) or not model["model_class_id"]:
        raise ValueError("invalid model_class_id")
    if not valid_sha(model["model_class_sha256"]):
        raise ValueError("invalid model_class_sha256")
    if not isinstance(model["exhaustive"], bool):
        raise ValueError("model_class.exhaustive must be boolean")
    if not isinstance(model["scope"], str) or not model["scope"]:
        raise ValueError("model_class.scope is required")
    attestation = model["completeness_attestation_sha256"]
    if model["exhaustive"] and not valid_sha(attestation):
        raise ValueError("exhaustive model class requires completeness attestation digest")
    if not model["exhaustive"] and attestation is not None and not valid_sha(attestation):
        raise ValueError("invalid completeness attestation digest")
    compat = _exact_keys(model["compatibility"], {"metric", "threshold"}, "compatibility")
    if compat["metric"] != "normalized_forward_residual_l2":
        raise ValueError("unsupported compatibility metric")
    threshold = compat["threshold"]
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or threshold < 0:
        raise ValueError("invalid compatibility threshold")

    queries = case["queries"]
    if not isinstance(queries, list) or not queries:
        raise ValueError("queries must be a non-empty array")
    query_ids: set[str] = set()
    for q in queries:
        _exact_keys(q, {"query_id", "property", "target_scope", "value_type"}, "query")
        for key in ("query_id", "property", "target_scope", "value_type"):
            if not isinstance(q[key], str) or not q[key]:
                raise ValueError(f"query.{key} is required")
        if q["query_id"] in query_ids:
            raise ValueError("duplicate query_id")
        if q["value_type"] not in {"boolean", "string", "integer", "number"}:
            raise ValueError("unsupported query value_type")
        query_ids.add(q["query_id"])

    hypotheses = case["hypotheses"]
    if not isinstance(hypotheses, list) or not hypotheses:
        raise ValueError("hypotheses must be a non-empty array")
    hypothesis_ids: set[str] = set()
    for h in hypotheses:
        _exact_keys(h, {"hypothesis_id", "predicted_observation_sha256", "normalized_forward_residual", "parameterization_sha256", "query_values"}, "hypothesis")
        hid = h["hypothesis_id"]
        if not isinstance(hid, str) or not hid or hid in hypothesis_ids:
            raise ValueError("invalid or duplicate hypothesis_id")
        hypothesis_ids.add(hid)
        if not valid_sha(h["predicted_observation_sha256"]) or not valid_sha(h["parameterization_sha256"]):
            raise ValueError(f"invalid hypothesis digest: {hid}")
        residual = h["normalized_forward_residual"]
        if isinstance(residual, bool) or not isinstance(residual, (int, float)) or not math.isfinite(residual) or residual < 0:
            raise ValueError(f"invalid hypothesis residual: {hid}")
        values = _exact_keys(h["query_values"], query_ids, f"hypothesis[{hid}].query_values")
        # JSON scalars only: a query returns one atomic value under a fixed ontology.
        for q in queries:
            value = values[q["query_id"]]
            if q["value_type"] == "boolean" and not isinstance(value, bool):
                raise ValueError(f"query value must be boolean: {hid}/{q['query_id']}")
            if q["value_type"] == "string" and not isinstance(value, str):
                raise ValueError(f"query value must be string: {hid}/{q['query_id']}")
            if q["value_type"] == "integer" and (not isinstance(value, int) or isinstance(value, bool)):
                raise ValueError(f"query value must be integer: {hid}/{q['query_id']}")
            if q["value_type"] == "number" and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)):
                raise ValueError(f"query value must be finite number: {hid}/{q['query_id']}")


def _value_key(value: Any) -> str:
    return canonical(value).decode("utf-8")


def hypothesis_set_digest(hypotheses: list[dict[str, Any]]) -> str:
    ordered = sorted(hypotheses, key=lambda h: h["hypothesis_id"])
    return digest(ordered)


def compute_certificate(case: dict[str, Any], query_id: str) -> dict[str, Any]:
    validate_case(case)
    query = next((q for q in case["queries"] if q["query_id"] == query_id), None)
    if query is None:
        raise ValueError(f"unknown query_id: {query_id}")
    threshold = float(case["model_class"]["compatibility"]["threshold"])
    admissible = sorted(
        (h for h in case["hypotheses"] if h["normalized_forward_residual"] <= threshold),
        key=lambda h: h["hypothesis_id"],
    )
    values_by_key: dict[str, Any] = {}
    for hypothesis in admissible:
        value = hypothesis["query_values"][query_id]
        values_by_key[_value_key(value)] = value
    values = [values_by_key[key] for key in sorted(values_by_key)]
    exhaustive = case["model_class"]["exhaustive"]
    if not admissible:
        disposition = "not_estimable"
        witness = None
    elif len(values) == 1 and exhaustive:
        disposition = "identified_within_declared_class"
        witness = None
    elif len(values) > 1:
        disposition = "non_identified_within_declared_class" if exhaustive else "non_identified_within_candidate_set"
        witness = None
        for i, left in enumerate(admissible):
            for right in admissible[i + 1:]:
                left_value = left["query_values"][query_id]
                right_value = right["query_values"][query_id]
                if _value_key(left_value) != _value_key(right_value):
                    witness = {
                        "hypothesis_ids": [left["hypothesis_id"], right["hypothesis_id"]],
                        "query_values": [left_value, right_value],
                        "normalized_residuals": [left["normalized_forward_residual"], right["normalized_forward_residual"]],
                    }
                    break
            if witness is not None:
                break
    else:
        disposition = "unresolved_in_candidate_set"
        witness = None

    return {
        "schema_version": CERT_SCHEMA,
        "case_id": case["case_id"],
        "query_id": query_id,
        "observation_audio_sha256": case["observation"]["audio_sha256"],
        "model_class_sha256": case["model_class"]["model_class_sha256"],
        "hypothesis_set_sha256": hypothesis_set_digest(case["hypotheses"]),
        "admissible_hypothesis_ids": [h["hypothesis_id"] for h in admissible],
        "identified_values": values,
        "disposition": disposition,
        "completeness_attestation_sha256": case["model_class"]["completeness_attestation_sha256"],
        "witness": witness,
        "scope": case["model_class"]["scope"],
    }


def verify_certificate(case: dict[str, Any], claimed: dict[str, Any]) -> dict[str, Any]:
    validate_case(case)
    _exact_keys(claimed, {"schema_version", "case_id", "query_id", "observation_audio_sha256", "model_class_sha256", "hypothesis_set_sha256", "admissible_hypothesis_ids", "identified_values", "disposition", "completeness_attestation_sha256", "witness", "scope"}, "certificate")
    expected = compute_certificate(case, claimed["query_id"])
    return {
        "valid": claimed == expected,
        "expected": expected,
        "claimed": claimed,
        "errors": [] if claimed == expected else ["certificate differs from recomputed identified set, disposition, class scope, or witness"],
    }


def score_run(cases: list[dict[str, Any]], run: dict[str, Any]) -> dict[str, Any]:
    _exact_keys(run, {"schema_version", "system_id_sha256", "configuration_sha256", "certificates"}, "run")
    if run["schema_version"] != RUN_SCHEMA:
        raise ValueError("unsupported run schema")
    if not valid_sha(run["system_id_sha256"]) or not valid_sha(run["configuration_sha256"]):
        raise ValueError("invalid run identity digest")
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases must be a non-empty array")
    case_index: dict[str, dict[str, Any]] = {}
    for case in cases:
        validate_case(case)
        if case["case_id"] in case_index:
            raise ValueError(f"duplicate case_id: {case['case_id']}")
        case_index[case["case_id"]] = case
    if not isinstance(run["certificates"], list):
        raise ValueError("certificates must be array")
    expected_pairs = {(case["case_id"], q["query_id"]) for case in cases for q in case["queries"]}
    seen: set[tuple[str, str]] = set()
    outcomes = []
    false_singleton = false_abstention = invalid = 0
    for cert in run["certificates"]:
        if not isinstance(cert, dict):
            raise ValueError("certificate must be object")
        pair = (cert.get("case_id"), cert.get("query_id"))
        if pair not in expected_pairs:
            raise ValueError(f"unknown case/query pair: {pair}")
        if pair in seen:
            raise ValueError(f"duplicate certificate: {pair}")
        seen.add(pair)
        result = verify_certificate(case_index[pair[0]], cert)
        valid = result["valid"]
        if not valid:
            invalid += 1
        expected = result["expected"]
        claimed_disposition = cert.get("disposition")
        expected_disposition = expected["disposition"]
        expected_singleton = expected_disposition == "identified_within_declared_class"
        claimed_singleton = claimed_disposition == "identified_within_declared_class"
        if claimed_singleton and not expected_singleton:
            false_singleton += 1
        if expected_singleton and not claimed_singleton:
            false_abstention += 1
        outcomes.append({
            "case_id": pair[0], "query_id": pair[1], "certificate_valid": valid,
            "expected_disposition": expected_disposition, "claimed_disposition": claimed_disposition,
            "expected_identified_values": expected["identified_values"],
            "claimed_identified_values": cert.get("identified_values"),
        })
    if seen != expected_pairs:
        raise ValueError(f"incomplete certificate matrix; missing={sorted(expected_pairs-seen)}")
    total = len(expected_pairs)
    return {
        "schema_version": REPORT_SCHEMA,
        "system_id_sha256": run["system_id_sha256"],
        "case_count": len(cases),
        "query_count": total,
        "valid_certificate_count": total - invalid,
        "identified_set_exact_accuracy": (total - invalid) / total if total else None,
        "false_singleton_count": false_singleton,
        "false_abstention_count": false_abstention,
        "invalid_certificate_count": invalid,
        "outcomes": outcomes,
        "claim_boundary": "Finite-class reference evaluator only. Positive identification is conditional on the supplied exhaustive model-class attestation and compatibility rule; it is not a proof that every physically possible explanation has been enumerated.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    case_payload = json.loads(args.cases.read_text())
    run = json.loads(args.run.read_text())
    if set(case_payload) != {"schema_version", "cases"} or case_payload["schema_version"] != "mel-hear-026-case-set-v0.1":
        raise ValueError("invalid case-set envelope")
    report = score_run(case_payload["cases"], run)
    payload = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
