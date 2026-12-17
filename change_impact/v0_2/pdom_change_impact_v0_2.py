#!/usr/bin/env python3
"""Governance-gated PDOM change-impact evaluation.

Verifies externally pinned model/approval bytes and the presence of review
metadata. It does NOT authenticate reviewer identities, signatures or model
completeness. Impact analysis never requalifies anything.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import sys
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pdom_change_impact_v0_1 import analyze_change_impact as analyze_v01

HEX64 = re.compile(r"^[a-fA-F0-9]{64}$")
MODEL_KEYS = {"schema_version", "model_id", "model_revision", "effective_from", "expires_at", "model_owner", "scope_registry", "evidence", "claims", "coverage_declaration"}
APPROVAL_KEYS = {"schema_version", "approval_id", "model_id", "model_revision", "model_sha256", "approval_status", "valid_from", "valid_until", "required_reviewer_roles", "minimum_distinct_reviewers", "reviewers", "approval_policy_ref"}
CHANGE_KEYS = {"change_id", "observed_at", "changed_paths", "source_event_ref", "source_digest"}


class GovernanceError(ValueError):
    pass


def _unique_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise GovernanceError(f"duplicate_json_key:{key}")
        out[key] = value
    return out


def _load(raw: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise GovernanceError(f"{label}_invalid_json_utf8") from None
    if not isinstance(value, dict):
        raise GovernanceError(f"{label}_root_must_be_object")
    return value


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _time(value: Any, field: str) -> datetime:
    if not _text(value):
        raise GovernanceError(f"{field}_missing")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    except (TypeError, ValueError):
        raise GovernanceError(f"{field}_invalid_datetime") from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise GovernanceError(f"{field}_timezone_required")
    return parsed.astimezone(timezone.utc)


def _pin(value: str | None, label: str) -> str:
    if not isinstance(value, str) or not HEX64.fullmatch(value):
        raise GovernanceError(f"{label}_external_pin_required_and_must_be_sha256")
    return value.lower()


def _string_array(value: Any, field: str, minimum: int = 1) -> list[str]:
    if not isinstance(value, list) or len(value) < minimum or any(not _text(x) for x in value):
        raise GovernanceError(f"{field}_must_be_string_array")
    if len(value) != len(set(value)):
        raise GovernanceError(f"{field}_duplicates")
    return value


def _validate_model(model: dict[str, Any], when: datetime) -> dict[str, Any]:
    if set(model) != MODEL_KEYS:
        missing = sorted(MODEL_KEYS - set(model))
        extra = sorted(set(model) - MODEL_KEYS)
        raise GovernanceError(f"model_fields_invalid:missing={','.join(missing)}:extra={','.join(extra)}")
    if model.get("schema_version") != "0.2" or not _text(model.get("model_id")) or not _text(model.get("model_revision")):
        raise GovernanceError("model_identity_invalid")
    effective = _time(model["effective_from"], "model_effective_from")
    expires = _time(model["expires_at"], "model_expires_at")
    if expires <= effective or not effective <= when <= expires:
        raise GovernanceError("model_not_effective_at_evaluation_time")
    owner = model["model_owner"]
    owner_keys = {"owner_ref", "accountability_role", "change_control_ref"}
    if not isinstance(owner, dict) or set(owner) != owner_keys or any(not _text(owner.get(k)) for k in owner_keys):
        raise GovernanceError("model_owner_metadata_invalid")

    registry = model["scope_registry"]
    if not isinstance(registry, dict) or not registry:
        raise GovernanceError("scope_registry_invalid")
    simple_registry = {}
    for path, entry in registry.items():
        if not _text(path) or not isinstance(entry, dict):
            raise GovernanceError("scope_registry_entry_invalid")
        required = {"impact_domains", "mapping_owner_ref", "rationale_ref", "review_receipt_ref", "severity", "last_reviewed_at", "review_due_at"}
        if set(entry) != required:
            raise GovernanceError(f"scope_registry_fields_invalid:{path}")
        domains = _string_array(entry["impact_domains"], f"scope_domains:{path}")
        for key in ("mapping_owner_ref", "rationale_ref", "review_receipt_ref"):
            if not _text(entry[key]):
                raise GovernanceError(f"scope_registry_{key}_missing:{path}")
        if entry["severity"] not in ("critical", "high", "moderate", "low"):
            raise GovernanceError(f"scope_registry_severity_invalid:{path}")
        reviewed = _time(entry["last_reviewed_at"], f"scope_reviewed_at:{path}")
        due = _time(entry["review_due_at"], f"scope_review_due_at:{path}")
        if due <= reviewed:
            raise GovernanceError(f"scope_review_interval_reversed:{path}")
        if when > due:
            raise GovernanceError(f"scope_mapping_review_overdue:{path}")
        simple_registry[path] = domains

    evidence = []
    evidence_ids = set()
    if not isinstance(model["evidence"], list) or not model["evidence"]:
        raise GovernanceError("evidence_must_be_nonempty_array")
    for index, item in enumerate(model["evidence"]):
        keys = {"evidence_id", "impact_domains", "depends_on", "evidence_owner_ref", "evidence_type", "source_ref"}
        if not isinstance(item, dict) or set(item) != keys:
            raise GovernanceError(f"evidence_fields_invalid:{index}")
        eid = item["evidence_id"]
        if not _text(eid) or eid in evidence_ids:
            raise GovernanceError(f"evidence_id_invalid_or_duplicate:{index}")
        evidence_ids.add(eid)
        _string_array(item["impact_domains"], f"evidence_domains:{eid}")
        _string_array(item["depends_on"], f"evidence_dependencies:{eid}", 0)
        if any(not _text(item[k]) for k in ("evidence_owner_ref", "evidence_type", "source_ref")):
            raise GovernanceError(f"evidence_governance_metadata_missing:{eid}")
        evidence.append({"evidence_id": eid, "impact_domains": item["impact_domains"], "depends_on": item["depends_on"]})

    claims = []
    claim_ids = set()
    if not isinstance(model["claims"], list) or not model["claims"]:
        raise GovernanceError("claims_must_be_nonempty_array")
    for index, item in enumerate(model["claims"]):
        keys = {"claim_id", "requires_evidence", "sensitive_domains", "claim_authority_ref", "requalification_gate_ref"}
        if not isinstance(item, dict) or set(item) != keys:
            raise GovernanceError(f"claim_fields_invalid:{index}")
        cid = item["claim_id"]
        if not _text(cid) or cid in claim_ids:
            raise GovernanceError(f"claim_id_invalid_or_duplicate:{index}")
        claim_ids.add(cid)
        _string_array(item["requires_evidence"], f"claim_evidence:{cid}")
        _string_array(item["sensitive_domains"], f"claim_domains:{cid}")
        if any(not _text(item[k]) for k in ("claim_authority_ref", "requalification_gate_ref")):
            raise GovernanceError(f"claim_authority_metadata_missing:{cid}")
        claims.append({"claim_id": cid, "requires_evidence": item["requires_evidence"], "sensitive_domains": item["sensitive_domains"]})

    coverage = model["coverage_declaration"]
    coverage_keys = {"change_inventory_ref", "review_scope_ref", "unknown_change_policy", "owner_attestation_ref", "reviewed_at", "review_due_at"}
    if not isinstance(coverage, dict) or set(coverage) != coverage_keys:
        raise GovernanceError("coverage_declaration_invalid")
    for key in ("change_inventory_ref", "review_scope_ref", "owner_attestation_ref"):
        if not _text(coverage[key]):
            raise GovernanceError(f"coverage_{key}_missing")
    if coverage["unknown_change_policy"] != "block_all_claims":
        raise GovernanceError("unknown_change_policy_must_block_all_claims")
    coverage_reviewed = _time(coverage["reviewed_at"], "coverage_reviewed_at")
    coverage_due = _time(coverage["review_due_at"], "coverage_review_due_at")
    if coverage_due <= coverage_reviewed or when > coverage_due:
        raise GovernanceError("coverage_review_interval_invalid_or_overdue")

    registered = {d for domains in simple_registry.values() for d in domains}
    declared = {d for item in evidence for d in item["impact_domains"]}
    declared.update(d for item in claims for d in item["sensitive_domains"])
    if declared - registered:
        raise GovernanceError("unregistered_impact_domains:" + ",".join(sorted(declared - registered)))
    orphaned = sorted(registered - declared)
    if orphaned:
        raise GovernanceError("scope_domains_without_evidence_or_claim_dependency:" + ",".join(orphaned))
    return {"scope_registry": simple_registry, "evidence": evidence, "claims": claims}


def _validate_approval(approval: dict[str, Any], model: dict[str, Any], model_digest: str, approval_digest: str, when: datetime) -> dict[str, Any]:
    if set(approval) != APPROVAL_KEYS:
        raise GovernanceError("approval_fields_missing_or_unexpected")
    if approval.get("schema_version") != "0.1" or approval.get("approval_status") != "approved":
        raise GovernanceError("approval_record_not_approved")
    if not _text(approval.get("approval_id")) or not _text(approval.get("approval_policy_ref")):
        raise GovernanceError("approval_record_identity_or_policy_missing")
    if approval.get("model_id") != model.get("model_id") or approval.get("model_revision") != model.get("model_revision"):
        raise GovernanceError("approval_record_model_identity_mismatch")
    digest = approval.get("model_sha256")
    if not isinstance(digest, str) or not HEX64.fullmatch(digest) or digest.lower() != model_digest:
        raise GovernanceError("approval_record_model_digest_mismatch")
    valid_from = _time(approval.get("valid_from"), "approval_valid_from")
    valid_until = _time(approval.get("valid_until"), "approval_valid_until")
    if valid_until <= valid_from or not valid_from <= when <= valid_until:
        raise GovernanceError("approval_record_not_valid_at_evaluation_time")
    roles = _string_array(approval.get("required_reviewer_roles"), "required_reviewer_roles")
    minimum = approval.get("minimum_distinct_reviewers")
    if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 2:
        raise GovernanceError("approval_minimum_reviewer_quorum_invalid")
    reviewers = approval.get("reviewers")
    if not isinstance(reviewers, list) or len(reviewers) < minimum:
        raise GovernanceError("approval_reviewer_quorum_not_met")
    reviewer_ids, reviewer_roles = set(), set()
    for i, reviewer in enumerate(reviewers):
        keys = {"reviewer_ref", "reviewer_role", "authority_ref", "review_receipt_ref", "signature_ref", "approved_at", "independent_of_model_authoring"}
        if not isinstance(reviewer, dict) or set(reviewer) != keys:
            raise GovernanceError(f"reviewer_fields_invalid:{i}")
        if any(not _text(reviewer.get(k)) for k in keys - {"independent_of_model_authoring"}):
            raise GovernanceError(f"reviewer_reference_missing:{i}")
        if not isinstance(reviewer["independent_of_model_authoring"], bool):
            raise GovernanceError(f"reviewer_independence_declaration_invalid:{i}")
        if reviewer["reviewer_ref"] in reviewer_ids:
            raise GovernanceError("duplicate_reviewer_identity")
        reviewer_ids.add(reviewer["reviewer_ref"])
        reviewer_roles.add(reviewer["reviewer_role"])
        if _time(reviewer["approved_at"], f"reviewer_approved_at:{i}") > when:
            raise GovernanceError(f"reviewer_approval_in_future:{i}")
    if len(reviewer_ids) < minimum or not set(roles).issubset(reviewer_roles):
        raise GovernanceError("approval_reviewer_role_quorum_not_met")
    if not any(r["independent_of_model_authoring"] for r in reviewers):
        raise GovernanceError("approval_requires_independent_model_reviewer")
    return {"approval_id": approval["approval_id"], "approval_sha256": approval_digest, "reviewers_present": len(reviewer_ids), "required_roles": roles}


def evaluate_governed_change(model_bytes: bytes, approval_bytes: bytes, change_bytes: bytes,
                             expected_model_sha256: str | None, expected_approval_sha256: str | None,
                             evaluation_time: str) -> dict[str, Any]:
    try:
        model_digest = hashlib.sha256(model_bytes).hexdigest()
        approval_digest = hashlib.sha256(approval_bytes).hexdigest()
        if model_digest != _pin(expected_model_sha256, "model"):
            raise GovernanceError("model_digest_does_not_match_external_pin")
        if approval_digest != _pin(expected_approval_sha256, "approval_record"):
            raise GovernanceError("approval_digest_does_not_match_external_pin")
        when = _time(evaluation_time, "evaluation_time")
        model = _load(model_bytes, "model")
        approval = _load(approval_bytes, "approval_record")
        change = _load(change_bytes, "change")
        converted = _validate_model(model, when)
        approval_info = _validate_approval(approval, model, model_digest, approval_digest, when)
        if set(change) != CHANGE_KEYS:
            raise GovernanceError("change_event_fields_invalid")
        if not _text(change["change_id"]) or not _text(change["source_event_ref"]):
            raise GovernanceError("change_event_identity_invalid")
        if not isinstance(change["source_digest"], str) or not HEX64.fullmatch(change["source_digest"]):
            raise GovernanceError("change_event_source_digest_invalid")
        observed = _time(change["observed_at"], "change_observed_at")
        if observed > when:
            raise GovernanceError("change_event_in_future")
        if observed < _time(model["effective_from"], "model_effective_from"):
            raise GovernanceError("change_predates_model_effective_time")
        paths = change["changed_paths"]
        if not isinstance(paths, list) or not paths or any(not _text(p) for p in paths):
            raise GovernanceError("changed_paths_missing_or_invalid")
        simple_model = {"schema_version": "0.1", "model_id": model["model_id"], **converted}
        simple_change = {"change_id": change["change_id"], "changed_paths": paths}
        result = analyze_v01(json.dumps(simple_model, sort_keys=True).encode(), json.dumps(simple_change, sort_keys=True).encode())
        normalized_change_digest = result.get("change_sha256")
        result.update({
            "index_sha256": model_digest,
            "change_sha256": hashlib.sha256(change_bytes).hexdigest(),
            "normalized_change_sha256": normalized_change_digest,
            "change_event_source_ref": change["source_event_ref"],
            "change_event_source_digest": change["source_digest"],
            "model_revision": model["model_revision"],
            "model_sha256": model_digest,
            "approval_record_sha256": approval_digest,
            "approval_record_id": approval["approval_id"],
            "approval_evidence_status": "DIGEST_PIN_MATCHED_REVIEW_REFERENCES_PRESENT_NOT_AUTHENTICATED",
            "model_ownership_status": "DECLARED_OWNER_AND_SCOPE_REVIEW_METADATA_PRESENT_NOT_AUTHENTICATED",
            "coverage_declaration_ref": model["coverage_declaration"]["owner_attestation_ref"],
            "evaluation_time": when.isoformat().replace("+00:00", "Z"),
            "approval_reviewers_present": approval_info["reviewers_present"],
            "approval_required_roles": approval_info["required_roles"],
            "reasons": result.get("reasons", []) + [
                "reviewer_identity_and_signature_refs_not_cryptographically_authenticated",
                "scope_model_completeness_is_an_owner_attested_assumption"
            ]
        })
        return result
    except GovernanceError as exc:
        return {"disposition": "BLOCKED", "reasons": [str(exc)], "claims": [], "model_trust_status": "NOT_ESTABLISHED"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--change", type=Path, required=True)
    parser.add_argument("--expected-model-sha256", required=True)
    parser.add_argument("--expected-approval-sha256", required=True)
    parser.add_argument("--evaluation-time", required=True, help="Timezone-aware ISO-8601 time for deterministic replay")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = evaluate_governed_change(args.model.read_bytes(), args.approval.read_bytes(), args.change.read_bytes(),
                                          args.expected_model_sha256, args.expected_approval_sha256, args.evaluation_time)
    except OSError as exc:
        result = {"disposition": "BLOCKED", "reasons": [f"input_io_error:{exc}"], "claims": []}
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0 if result["disposition"] == "IMPACT_ANALYSIS_COMPLETE_NOT_REQUALIFIED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
