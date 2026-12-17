#!/usr/bin/env python3
"""Offline PDOM evidence-bundle integrity auditor.

This tool verifies file integrity and selected internal reference relationships.
It does NOT authenticate authors, validate scientific methods, establish
metrological traceability, verify digital signatures, or qualify a process.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

# Versioned local adapters used for deterministic projection replay. Replay checks
# consistency with exact source/profile bytes; it does not validate unit semantics.
_ADAPTER_ROOT = Path(__file__).resolve().parents[1] / "interop"
if str(_ADAPTER_ROOT) not in sys.path:
    sys.path.insert(0, str(_ADAPTER_ROOT))
try:
    from pdom_trace_adapter_v0_1 import normalize_trace_bytes as _normalize_v01
    from pdom_trace_adapter_v0_2 import normalize_trace_bytes as _normalize_v02
except ImportError:  # Keep core bundle audit usable when adapters are not installed.
    _normalize_v01 = None
    _normalize_v02 = None

VALID_ROLES = {
    "process_passport", "study_record", "preregistration", "calibration",
    "method", "raw_data", "analysis", "result", "safety_review",
    "byproduct_report", "waste_route", "process_trace", "adapter_profile", "normalized_trace_receipt", "other",
}
SHA256_RE = re.compile(r"^[a-fA-F0-9]{64}$")


def _nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _parse_aware_datetime(value: Any, field: str) -> datetime:
    if not _nonempty(value):
        raise ValueError(f"{field}_missing")
    try:
        normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
        parsed = datetime.fromisoformat(normalized)
    except (TypeError, ValueError):
        raise ValueError(f"{field}_invalid_datetime") from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field}_timezone_required")
    return parsed


def _safe_bundle_file(root: Path, relative: Any) -> tuple[Path | None, str | None]:
    if not _nonempty(relative):
        return None, "artifact_path_missing"
    if "\\" in relative or ":" in relative:
        return None, "artifact_path_unsafe"
    posix = PurePosixPath(relative)
    if posix.is_absolute() or any(part in ("", ".", "..") for part in posix.parts):
        return None, "artifact_path_unsafe"
    candidate = root.joinpath(*posix.parts)
    try:
        current = candidate
        while current != root and root in current.parents:
            if current.is_symlink():
                return None, "artifact_path_symlink_forbidden"
            current = current.parent
        resolved = candidate.resolve(strict=False)
        if not resolved.is_relative_to(root):
            return None, "artifact_path_escapes_bundle"
    except (OSError, RuntimeError):
        return None, "artifact_path_resolution_failed"
    if not candidate.is_file():
        return candidate, "artifact_file_missing"
    return candidate, None


def audit_bundle(index_path: Path, bundle_root: Path, expected_index_sha256: str | None = None) -> dict[str, Any]:
    """Audit a PDOM bundle. Hash correctness is not source authenticity."""
    blocked: list[str] = []
    rejected: list[str] = []
    verified_files = 0
    normalized_quality_checked = 0
    normalized_quality_not_assessed = 0
    root = bundle_root.resolve()

    try:
        index_bytes = index_path.read_bytes()
        index_digest = hashlib.sha256(index_bytes).hexdigest()
        if expected_index_sha256 is not None:
            if not isinstance(expected_index_sha256, str) or not SHA256_RE.fullmatch(expected_index_sha256):
                return {"disposition": "REJECTED", "reasons": ["expected_index_sha256_invalid"], "files_verified": 0}
            if index_digest.lower() != expected_index_sha256.lower():
                return {"disposition": "REJECTED", "reasons": ["index_digest_pin_mismatch"], "files_verified": 0, "index_sha256": index_digest}
        index = json.loads(index_bytes.decode("utf-8"))
    except FileNotFoundError:
        return {"disposition": "REJECTED", "reasons": ["index_file_missing"], "files_verified": 0}
    except (json.JSONDecodeError, UnicodeDecodeError):
        return {"disposition": "REJECTED", "reasons": ["index_file_invalid_json_or_encoding"], "files_verified": 0}

    if not isinstance(index, dict):
        return {"disposition": "REJECTED", "reasons": ["index_root_must_be_object"], "files_verified": 0}

    for key in ("bundle_id", "schema_version", "artifacts", "required_artifact_ids", "required_roles", "claim_ceiling"):
        if key not in index:
            blocked.append(f"index_missing_{key}")
    if blocked:
        return {"disposition": "BLOCKED", "reasons": sorted(blocked), "files_verified": 0}

    if index.get("schema_version") != "0.1":
        rejected.append("unsupported_bundle_schema_version")
    if not _nonempty(index.get("bundle_id")):
        rejected.append("bundle_id_must_be_nonempty")
    valid_claim_ceilings = {"structural_only", "feasibility", "descriptive", "comparative", "external_replication"}
    if not isinstance(index.get("claim_ceiling"), str) or index.get("claim_ceiling") not in valid_claim_ceilings:
        rejected.append("claim_ceiling_invalid")
    artifacts = index.get("artifacts")
    required_ids = index.get("required_artifact_ids")
    required_roles = index.get("required_roles")
    if not isinstance(artifacts, list):
        rejected.append("artifacts_must_be_array")
        artifacts = []
    if not isinstance(required_ids, list) or any(not _nonempty(x) for x in required_ids):
        rejected.append("required_artifact_ids_must_be_nonempty_string_array")
        required_ids = []
    if not isinstance(required_roles, list) or any(not isinstance(x, str) or x not in VALID_ROLES for x in required_roles):
        rejected.append("required_roles_invalid")
        required_roles = []
    if len(required_ids) != len(set(required_ids)):
        rejected.append("required_artifact_ids_duplicated")
    if len(required_roles) != len(set(required_roles)):
        rejected.append("required_roles_duplicated")

    by_id: dict[str, dict[str, Any]] = {}
    seen_paths: dict[str, str] = {}
    for idx, artifact in enumerate(artifacts):
        if not isinstance(artifact, dict):
            rejected.append(f"artifact_{idx}_must_be_object")
            continue
        aid = artifact.get("artifact_id")
        if not _nonempty(aid):
            rejected.append(f"artifact_{idx}_id_missing")
            continue
        if aid in by_id:
            rejected.append(f"duplicate_artifact_id:{aid}")
        else:
            by_id[aid] = artifact
        role = artifact.get("role")
        if not _nonempty(artifact.get("media_type")):
            rejected.append(f"artifact_{aid}_media_type_missing")
        if not isinstance(role, str) or role not in VALID_ROLES:
            rejected.append(f"artifact_{aid}_role_invalid")
        path = artifact.get("path")
        if _nonempty(path):
            if path in seen_paths:
                rejected.append(f"duplicate_artifact_path:{path}")
            else:
                seen_paths[path] = aid
        artifact_digest = artifact.get("sha256", "")
        if not isinstance(artifact_digest, str) or not SHA256_RE.fullmatch(artifact_digest):
            rejected.append(f"artifact_{aid}_sha256_invalid")
        try:
            _parse_aware_datetime(artifact.get("created_at"), f"artifact_{aid}_created_at")
        except ValueError as exc:
            rejected.append(str(exc))
        parents = artifact.get("parent_artifact_ids", [])
        if not isinstance(parents, list) or any(not _nonempty(p) for p in parents):
            rejected.append(f"artifact_{aid}_parents_invalid")
        elif len(parents) != len(set(parents)):
            rejected.append(f"artifact_{aid}_parents_duplicated")

    if rejected:
        return {"disposition": "REJECTED", "reasons": sorted(set(rejected)), "files_verified": 0}

    missing_ids = sorted(set(required_ids) - set(by_id))
    for aid in missing_ids:
        blocked.append(f"required_artifact_missing:{aid}")
    present_roles = {a.get("role") for a in by_id.values()}
    for role in sorted(set(required_roles) - present_roles):
        blocked.append(f"required_role_missing:{role}")

    # Validate declared provenance DAG references and cycles.
    graph: dict[str, list[str]] = {}
    for aid, artifact in by_id.items():
        parents = artifact.get("parent_artifact_ids", [])
        if not isinstance(parents, list):
            continue
        graph[aid] = parents
        for parent in parents:
            if parent not in by_id:
                blocked.append(f"artifact_parent_reference_missing:{aid}:{parent}")

    # Iterative Kahn traversal avoids recursion-depth failures on long chains.
    indegree = {node: 0 for node in graph}
    for child, parents in graph.items():
        for parent in parents:
            if parent in graph:
                indegree[parent] += 1
    ready = [node for node, degree in indegree.items() if degree == 0]
    processed = 0
    while ready:
        node = ready.pop()
        processed += 1
        for parent in graph.get(node, []):
            if parent in indegree:
                indegree[parent] -= 1
                if indegree[parent] == 0:
                    ready.append(parent)
    if processed != len(graph):
        rejected.append("artifact_provenance_cycle")

    # Check bundle-local paths and content digests.
    for aid, artifact in by_id.items():
        path, path_error = _safe_bundle_file(root, artifact.get("path"))
        if path_error:
            if path_error in {"artifact_path_unsafe", "artifact_path_symlink_forbidden", "artifact_path_escapes_bundle", "artifact_path_resolution_failed"}:
                rejected.append(f"{path_error}:{aid}")
            else:
                blocked.append(f"{path_error}:{aid}")
            continue
        assert path is not None
        hasher = hashlib.sha256()
        try:
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    hasher.update(chunk)
        except OSError:
            blocked.append(f"artifact_file_unreadable:{aid}")
            continue
        digest = hasher.hexdigest()
        if digest.lower() != artifact["sha256"].lower():
            blocked.append(f"artifact_digest_mismatch:{aid}")
        else:
            verified_files += 1

    # Measurement records must resolve to a calibration and method that actually
    # cover the time, instrument, measurand, domain and endpoint being measured.
    for aid, artifact in by_id.items():
        measurement = artifact.get("measurement")
        if measurement is None:
            continue
        if not isinstance(measurement, dict):
            rejected.append(f"measurement_context_invalid:{aid}")
            continue
        if artifact.get("role") != "raw_data":
            rejected.append(f"measurement_context_requires_raw_data_role:{aid}")
        for field in ("instrument_id", "measurand", "measured_at", "calibration_artifact_id", "method_artifact_id", "application_domain", "endpoint_id"):
            if not _nonempty(measurement.get(field)):
                blocked.append(f"measurement_context_missing:{aid}:{field}")
        if any(not _nonempty(measurement.get(field)) for field in ("calibration_artifact_id", "method_artifact_id", "measured_at")):
            continue
        try:
            measured_at = _parse_aware_datetime(measurement["measured_at"], f"measurement_{aid}_measured_at")
        except ValueError as exc:
            blocked.append(str(exc))
            continue
        calibration_id = measurement["calibration_artifact_id"]
        method_id = measurement["method_artifact_id"]
        calibration = by_id.get(calibration_id)
        method = by_id.get(method_id)
        if calibration is None or calibration.get("role") != "calibration":
            blocked.append(f"measurement_calibration_reference_invalid:{aid}")
        else:
            cal = calibration.get("calibration")
            if not isinstance(cal, dict):
                blocked.append(f"calibration_metadata_missing:{calibration_id}")
            else:
                try:
                    valid_from = _parse_aware_datetime(cal.get("valid_from"), f"calibration_{calibration_id}_valid_from")
                    valid_until = _parse_aware_datetime(cal.get("valid_until"), f"calibration_{calibration_id}_valid_until")
                    if valid_until < valid_from:
                        rejected.append(f"calibration_validity_interval_reversed:{calibration_id}")
                    elif not (valid_from <= measured_at <= valid_until):
                        blocked.append(f"calibration_not_valid_at_measurement:{aid}")
                except ValueError as exc:
                    blocked.append(str(exc))
                if cal.get("instrument_id") != measurement.get("instrument_id"):
                    blocked.append(f"calibration_instrument_mismatch:{aid}")
                measurands = cal.get("measurands")
                if not isinstance(measurands, list) or measurement.get("measurand") not in measurands:
                    blocked.append(f"calibration_measurand_mismatch:{aid}")
            if calibration_id not in artifact.get("parent_artifact_ids", []):
                blocked.append(f"measurement_calibration_not_in_lineage:{aid}")
        if method is None or method.get("role") != "method":
            blocked.append(f"measurement_method_reference_invalid:{aid}")
        else:
            scope = method.get("method_scope")
            if not isinstance(scope, dict):
                blocked.append(f"method_scope_missing:{method_id}")
            else:
                if scope.get("application_domain") != measurement.get("application_domain"):
                    blocked.append(f"method_domain_scope_mismatch:{aid}")
                if scope.get("endpoint_id") != measurement.get("endpoint_id"):
                    blocked.append(f"method_endpoint_scope_mismatch:{aid}")
            if method_id not in artifact.get("parent_artifact_ids", []):
                blocked.append(f"measurement_method_not_in_lineage:{aid}")

    # Normalized telemetry receipts must remain bound to exactly one native
    # trace and one adapter profile in their declared lineage.
    for aid, artifact in by_id.items():
        if artifact.get("role") != "normalized_trace_receipt":
            continue
        try:
            receipt_path, receipt_path_error = _safe_bundle_file(root, artifact.get("path"))
            if receipt_path_error or receipt_path is None:
                continue
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            blocked.append(f"normalized_trace_receipt_unreadable_or_invalid:{aid}")
            continue
        if not isinstance(receipt, dict):
            rejected.append(f"normalized_trace_receipt_root_invalid:{aid}")
            continue
        parents = artifact.get("parent_artifact_ids", [])
        parent_artifacts = [item for item in parents if item in by_id]
        trace_parents = [by_id[item] for item in parent_artifacts if by_id[item].get("role") == "process_trace"]
        profile_parents = [by_id[item] for item in parent_artifacts if by_id[item].get("role") == "adapter_profile"]
        if len(trace_parents) != 1 or len(profile_parents) != 1:
            blocked.append(f"normalized_trace_receipt_requires_one_trace_and_one_profile_parent:{aid}")
            continue
        trace_parent, profile_parent = trace_parents[0], profile_parents[0]
        try:
            trace_path, trace_path_error = _safe_bundle_file(root, trace_parent.get("path"))
            profile_path, profile_path_error = _safe_bundle_file(root, profile_parent.get("path"))
            if trace_path_error or profile_path_error or trace_path is None or profile_path is None:
                blocked.append(f"normalized_trace_receipt_parent_unreadable:{aid}")
                continue
            trace_bytes, profile_bytes = trace_path.read_bytes(), profile_path.read_bytes()
            trace_document = json.loads(trace_bytes.decode("utf-8"))
            profile_document = json.loads(profile_bytes.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            blocked.append(f"normalized_trace_receipt_parent_unreadable_or_invalid:{aid}")
            continue
        trace_digest = hashlib.sha256(trace_bytes).hexdigest()
        profile_digest = hashlib.sha256(profile_bytes).hexdigest()
        if receipt.get("source_native_trace_sha256") != trace_digest:
            blocked.append(f"normalized_trace_receipt_source_digest_mismatch:{aid}")
        if receipt.get("adapter_profile_sha256") != profile_digest:
            blocked.append(f"normalized_trace_receipt_profile_digest_mismatch:{aid}")
        if receipt.get("source_trace_ref") != trace_parent.get("path"):
            blocked.append(f"normalized_trace_receipt_source_ref_mismatch:{aid}")
        if receipt.get("source_native_trace_preserved_by_reference") is not True:
            rejected.append(f"normalized_trace_receipt_source_reference_not_preserved:{aid}")
        if receipt.get("claim_ceiling") != "telemetry_normalization_only_not_dose_or_qualification":
            rejected.append(f"normalized_trace_receipt_claim_ceiling_invalid:{aid}")
        if receipt.get("conversion_validation_status") != "declared_mapping_not_independently_verified":
            rejected.append(f"normalized_trace_receipt_conversion_claim_invalid:{aid}")

        # v0.2 binds event quality to a source field and exact adapter-profile map.
        # This checks consistency only; a source-declared "good" is not proof
        # that the controller or sensor is truthful or the measurement fit.
        receipt_version = receipt.get("receipt_version")
        expected_quality_state = None
        if receipt_version == "0.2":
            context = profile_document.get("quality_context") if isinstance(profile_document, dict) else None
            quality = receipt.get("source_quality")
            if not isinstance(context, dict) or not isinstance(quality, dict):
                blocked.append(f"normalized_trace_receipt_quality_context_missing:{aid}")
            else:
                native_path = context.get("native_path")
                mapping_ref = context.get("mapping_ref")
                code_map = context.get("code_map")
                if not isinstance(native_path, str) or not native_path or not isinstance(mapping_ref, str) or not mapping_ref or not isinstance(code_map, dict):
                    rejected.append(f"normalized_trace_receipt_quality_profile_invalid:{aid}")
                else:
                    native_value = trace_document
                    try:
                        for part in native_path.split("."):
                            if not isinstance(native_value, dict) or part not in native_value:
                                raise KeyError(part)
                            native_value = native_value[part]
                    except (KeyError, TypeError):
                        blocked.append(f"normalized_trace_receipt_quality_source_field_missing:{aid}")
                        native_value = None
                    if not isinstance(native_value, str) or not native_value:
                        blocked.append(f"normalized_trace_receipt_quality_source_value_invalid:{aid}")
                    else:
                        expected_quality_state = code_map.get(native_value, "unknown")
                        if quality.get("native_path") != native_path or quality.get("native_code") != native_value:
                            rejected.append(f"normalized_trace_receipt_quality_source_mismatch:{aid}")
                        if quality.get("mapping_ref") != mapping_ref:
                            rejected.append(f"normalized_trace_receipt_quality_mapping_ref_mismatch:{aid}")
                        if quality.get("mapping_status") != "declared_exact_code_mapping_not_independently_verified":
                            rejected.append(f"normalized_trace_receipt_quality_mapping_status_invalid:{aid}")
                        if quality.get("mapped_state") != expected_quality_state:
                            rejected.append(f"normalized_trace_receipt_quality_state_promotion:{aid}")
                        normalized_quality_checked += 1
                        if expected_quality_state != "good":
                            blocked.append(f"normalized_trace_receipt_source_quality_not_good:{aid}:{expected_quality_state}")
        elif receipt_version == "0.1":
            normalized_quality_not_assessed += 1
        else:
            rejected.append(f"normalized_trace_receipt_version_unsupported:{aid}")

        # Replay the full normalized projection from exact source/profile bytes.
        # This detects altered receipt values even if an attacker recalculates the
        # receipt artifact hash and bundle index. The same implementation performs
        # replay, so it is deterministic consistency, not independent semantics.
        try:
            replay_adapter = _normalize_v01 if receipt_version == "0.1" else _normalize_v02 if receipt_version == "0.2" else None
            if replay_adapter is None:
                blocked.append(f"normalized_trace_receipt_replay_adapter_unavailable:{aid}")
            else:
                replayed = replay_adapter(trace_bytes, profile_bytes)
                if replayed != receipt:
                    blocked.append(f"normalized_trace_receipt_replay_mismatch:{aid}")
        except Exception as exc:
            blocked.append(f"normalized_trace_receipt_replay_failed:{aid}:{type(exc).__name__}")

        readings = receipt.get("normalized_readings")
        if not isinstance(readings, list):
            rejected.append(f"normalized_trace_receipt_readings_invalid:{aid}")
            continue
        for reading_index, reading in enumerate(readings):
            if not isinstance(reading, dict):
                rejected.append(f"normalized_trace_receipt_reading_invalid:{aid}:{reading_index}")
                continue
            expected_measurement = reading.get("reading_kind") == "measured"
            if reading.get("is_measurement") is not expected_measurement:
                rejected.append(f"normalized_trace_receipt_reading_kind_promotion:{aid}:{reading_index}")
            if reading.get("uncertainty_status") == "not_reported" and (reading.get("native_uncertainty") is not None or reading.get("canonical_uncertainty") is not None):
                rejected.append(f"normalized_trace_receipt_missing_uncertainty_fabricated:{aid}:{reading_index}")
            if receipt_version == "0.2" and expected_quality_state is not None and reading.get("event_quality_state") != expected_quality_state:
                rejected.append(f"normalized_trace_receipt_reading_quality_state_mismatch:{aid}:{reading_index}")

    if rejected:
        disposition = "REJECTED"
    elif blocked:
        disposition = "BLOCKED"
    else:
        disposition = "PASS_BUNDLE_INTEGRITY_NOT_QUALIFIED"

    return {
        "disposition": disposition,
        "reasons": sorted(set(rejected + blocked)) or [
            "bundle_file_digests_and_declared_references_verified_only",
            "normalized_trace_receipts_replayed_from_exact_source_and_profile_bytes",
            "index_digest_is_not_pinned_to_an_external_trust_anchor" if expected_index_sha256 is None else "index_digest_matches_external_expected_value",
            "no_author_identity_signature_or_source_authenticity_verified",
            "no_metrological_traceability_or_measurement_fitness_claimed",
            "no_scientific_validity_safety_or_process_qualification_claimed",
            *([f"source_quality_not_assessed_for_{normalized_quality_not_assessed}_v0_1_receipts"] if normalized_quality_not_assessed else []),
        ],
        "files_verified": verified_files,
        "normalized_quality_events_checked": normalized_quality_checked,
        "normalized_quality_events_not_assessed": normalized_quality_not_assessed,
        "index_sha256": index_digest,
        "index_digest_pinned": expected_index_sha256 is not None,
        "artifacts_declared": len(by_id),
        "required_artifacts": len(required_ids),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True, help="Bundle index JSON")
    parser.add_argument("--root", type=Path, required=True, help="Bundle root directory")
    parser.add_argument("--expected-index-sha256", help="Optional digest obtained through an independent trusted channel")
    args = parser.parse_args(argv)
    result = audit_bundle(args.index, args.root, args.expected_index_sha256)
    print(json.dumps(result, indent=2, sort_keys=True))
    return {"PASS_BUNDLE_INTEGRITY_NOT_QUALIFIED": 0, "BLOCKED": 2, "REJECTED": 3}[result["disposition"]]


if __name__ == "__main__":
    raise SystemExit(main())
