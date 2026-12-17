#!/usr/bin/env python3
"""Fail-closed, scope-aware evidence invalidation for PDOM change events.

This computes dependency impact only. Evidence not marked invalidated is NOT
re-qualified; an external authority must review and requalify affected claims.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any


class ImpactError(ValueError):
    pass


def _unique_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ImpactError(f"duplicate_json_key:{key}")
        out[key] = value
    return out


def _nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _string_list(value: Any, field: str) -> list[str]:
    if not isinstance(value, list) or any(not _nonempty(x) for x in value):
        raise ImpactError(f"{field}_must_be_nonempty_string_array")
    if len(value) != len(set(value)):
        raise ImpactError(f"{field}_duplicates")
    return value


def _load(raw: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ImpactError(f"{label}_invalid_json_utf8") from None
    if not isinstance(value, dict):
        raise ImpactError(f"{label}_root_must_be_object")
    return value


def _validate_model(model: dict[str, Any]) -> tuple[dict[str, dict], dict[str, dict], dict[str, list[str]]]:
    expected = {"schema_version", "model_id", "scope_registry", "evidence", "claims"}
    for key in sorted(expected - set(model)):
        raise ImpactError(f"model_missing:{key}")
    extra = sorted(set(model) - expected)
    if extra:
        raise ImpactError("model_unexpected_fields:" + ",".join(extra))
    if model["schema_version"] != "0.1" or not _nonempty(model["model_id"]):
        raise ImpactError("model_identity_invalid")
    registry = model["scope_registry"]
    if not isinstance(registry, dict) or not registry:
        raise ImpactError("scope_registry_invalid")
    normalized_registry: dict[str, list[str]] = {}
    for path, domains in registry.items():
        if not _nonempty(path):
            raise ImpactError("scope_registry_path_invalid")
        normalized_registry[path] = _string_list(domains, f"scope_registry:{path}")

    evidence_list = model["evidence"]
    if not isinstance(evidence_list, list) or not evidence_list:
        raise ImpactError("evidence_must_be_nonempty_array")
    evidence: dict[str, dict] = {}
    for i, item in enumerate(evidence_list):
        if not isinstance(item, dict):
            raise ImpactError(f"evidence_{i}_must_be_object")
        eid = item.get("evidence_id")
        if not _nonempty(eid) or eid in evidence:
            raise ImpactError(f"evidence_{i}_id_missing_or_duplicate")
        _string_list(item.get("impact_domains"), f"evidence:{eid}:impact_domains")
        parents = item.get("depends_on")
        if not isinstance(parents, list) or any(not _nonempty(x) for x in parents):
            raise ImpactError(f"evidence:{eid}:depends_on_invalid")
        if len(parents) != len(set(parents)):
            raise ImpactError(f"evidence:{eid}:depends_on_duplicates")
        evidence[eid] = item

    for eid, item in evidence.items():
        for parent in item["depends_on"]:
            if parent not in evidence:
                raise ImpactError(f"evidence_parent_missing:{eid}:{parent}")

    indegree = {eid: len(item["depends_on"]) for eid, item in evidence.items()}
    children: dict[str, list[str]] = defaultdict(list)
    for child, item in evidence.items():
        for parent in item["depends_on"]:
            children[parent].append(child)
    ready = deque(sorted(eid for eid, degree in indegree.items() if degree == 0))
    visited = []
    while ready:
        node = ready.popleft()
        visited.append(node)
        for child in sorted(children[node]):
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    if len(visited) != len(evidence):
        raise ImpactError("evidence_dependency_cycle")

    claims_list = model["claims"]
    if not isinstance(claims_list, list) or not claims_list:
        raise ImpactError("claims_must_be_nonempty_array")
    claims: dict[str, dict] = {}
    for i, claim in enumerate(claims_list):
        if not isinstance(claim, dict):
            raise ImpactError(f"claim_{i}_must_be_object")
        cid = claim.get("claim_id")
        if not _nonempty(cid) or cid in claims:
            raise ImpactError(f"claim_{i}_id_missing_or_duplicate")
        required = _string_list(claim.get("requires_evidence"), f"claim:{cid}:requires_evidence")
        _string_list(claim.get("sensitive_domains"), f"claim:{cid}:sensitive_domains")
        for eid in required:
            if eid not in evidence:
                raise ImpactError(f"claim_evidence_missing:{cid}:{eid}")
        claims[cid] = claim

    registered_domains = {domain for domains in normalized_registry.values() for domain in domains}
    declared_domains = {domain for item in evidence.values() for domain in item["impact_domains"]}
    declared_domains.update(domain for item in claims.values() for domain in item["sensitive_domains"])
    undeclared = sorted(declared_domains - registered_domains)
    if undeclared:
        raise ImpactError("domain_not_registered:" + ",".join(undeclared))
    return evidence, claims, normalized_registry


def analyze_change_impact(index_bytes: bytes, change_bytes: bytes) -> dict[str, Any]:
    try:
        index = _load(index_bytes, "model")
        change = _load(change_bytes, "change")
        evidence, claims, registry = _validate_model(index)
    except ImpactError as exc:
        return {"disposition": "REJECTED", "reasons": [str(exc)], "claims": []}

    if set(change) != {"change_id", "changed_paths"}:
        return {"disposition": "REJECTED", "reasons": ["change_fields_missing_or_unexpected"], "claims": []}
    if not _nonempty(change.get("change_id")):
        return {"disposition": "REJECTED", "reasons": ["change_id_missing"], "claims": []}
    change_id = change["change_id"]
    paths = change.get("changed_paths")
    if not isinstance(paths, list) or not paths or any(not _nonempty(path) for path in paths):
        return {"disposition": "BLOCKED", "reasons": ["changed_paths_missing_or_invalid"], "claims": []}
    if len(paths) != len(set(paths)):
        return {"disposition": "REJECTED", "reasons": ["changed_paths_duplicated"], "claims": []}

    unknown = sorted(path for path in paths if path not in registry)
    if unknown:
        return {
            "disposition": "BLOCKED",
            "change_id": change_id,
            "model_id": index["model_id"],
            "reasons": [f"unclassified_change_path:{path}" for path in unknown],
            "index_sha256": hashlib.sha256(index_bytes).hexdigest(),
            "change_sha256": hashlib.sha256(change_bytes).hexdigest(),
            "changed_domains": [],
            "invalidated_evidence": [],
            "evidence_status": [],
            "claims": [{"claim_id": cid, "status": "BLOCKED_UNCLASSIFIED_CHANGE", "reasons": ["change_scope_unknown"]} for cid in sorted(claims)],
        }

    changed_domains = sorted({domain for path in paths for domain in registry[path]})
    if not changed_domains:
        return {"disposition": "BLOCKED", "reasons": ["change_domains_empty"], "claims": []}

    evidence_domains = {domain for item in evidence.values() for domain in item["impact_domains"]}
    claim_domains = {domain for item in claims.values() for domain in item["sensitive_domains"]}
    uncovered = sorted(set(changed_domains) - evidence_domains - claim_domains)
    if uncovered:
        return {
            "disposition": "BLOCKED",
            "change_id": change_id,
            "model_id": index["model_id"],
            "reasons": [f"change_domain_has_no_declared_dependency:{domain}" for domain in uncovered],
            "index_sha256": hashlib.sha256(index_bytes).hexdigest(),
            "change_sha256": hashlib.sha256(change_bytes).hexdigest(),
            "changed_domains": changed_domains,
            "invalidated_evidence": [],
            "evidence_status": [],
            "claims": [{"claim_id": cid, "status": "BLOCKED_UNMAPPED_CHANGE_IMPACT", "reasons": ["change_domain_not_in_claim_or_evidence_scope"]} for cid in sorted(claims)],
        }

    changed_set = set(changed_domains)
    direct = {eid for eid, item in evidence.items() if changed_set.intersection(item["impact_domains"])}
    stale = set(direct)
    queue = deque(sorted(direct))
    children: dict[str, list[str]] = defaultdict(list)
    for child, item in evidence.items():
        for parent in item["depends_on"]:
            children[parent].append(child)
    while queue:
        parent = queue.popleft()
        for child in sorted(children[parent]):
            if child not in stale:
                stale.add(child)
                queue.append(child)

    evidence_status = []
    for eid in sorted(evidence):
        evidence_status.append({
            "evidence_id": eid,
            "status": "INVALIDATED_BY_CHANGE" if eid in stale else "UNTOUCHED_BY_DECLARED_CHANGE_NOT_REQUALIFIED",
            "reasons": (["direct_scope_dependency_changed"] if eid in direct else
                        (["upstream_evidence_invalidated"] if eid in stale else [])),
        })

    claim_results = []
    for cid in sorted(claims):
        claim = claims[cid]
        scope_hits = sorted(changed_set.intersection(claim["sensitive_domains"]))
        stale_refs = sorted(set(claim["requires_evidence"]).intersection(stale))
        if scope_hits or stale_refs:
            reasons = [f"changed_domain:{d}" for d in scope_hits] + [f"required_evidence_invalidated:{e}" for e in stale_refs]
            status = "INVALIDATED_REQUALIFICATION_REQUIRED"
        else:
            reasons = ["no_declared_dependency_on_changed_domains"]
            status = "UNCHANGED_BY_DECLARED_CHANGE_NOT_REQUALIFIED"
        claim_results.append({"claim_id": cid, "status": status, "reasons": reasons})

    return {
        "disposition": "IMPACT_ANALYSIS_COMPLETE_NOT_REQUALIFIED",
        "change_id": change_id,
        "model_id": index["model_id"],
        "reasons": ["dependency_scoped_invalidation_computed_only", "unaffected_does_not_mean_requalified"],
        "index_sha256": hashlib.sha256(index_bytes).hexdigest(),
        "change_sha256": hashlib.sha256(change_bytes).hexdigest(),
        "changed_paths": sorted(paths),
        "changed_domains": changed_domains,
        "directly_affected_evidence": sorted(direct),
        "invalidated_evidence": sorted(stale),
        "evidence_status": evidence_status,
        "claims": claim_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--change", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = analyze_change_impact(args.model.read_bytes(), args.change.read_bytes())
    except OSError as exc:
        result = {"disposition": "BLOCKED", "reasons": [f"input_io_error:{exc}"]}
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return {"IMPACT_ANALYSIS_COMPLETE_NOT_REQUALIFIED": 0, "BLOCKED": 2, "REJECTED": 3}[result["disposition"]]


if __name__ == "__main__":
    raise SystemExit(main())
