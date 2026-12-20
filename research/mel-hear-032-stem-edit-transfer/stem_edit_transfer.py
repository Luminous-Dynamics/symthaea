#!/usr/bin/env python3
"""Fail-closed MEL-HEAR-032 multi-stage stem-edit transfer contract.

This adapter composes the exact MEL-HEAR-025 manifest validator. It does not
reimplement source separation, acoustic observer calibration, edit validity,
human adjudication, or provider execution authentication.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import struct
import sys
import wave
from pathlib import Path
from typing import Any

SCHEMA = "mel-hear-032-stem-edit-contract-v0.1"
REPORT_SCHEMA = "mel-hear-032-stem-edit-report-v0.1"
ROLES = (
    "drums", "bass", "vocals", "piano", "acoustic_guitar", "electric_guitar",
    "strings", "brass", "woodwinds", "synthesizer", "percussion", "other",
)
ROOT = Path(__file__).resolve().parents[2]
TRANSFER_SCORER = ROOT / "research" / "mel-hear-025-transfer-bench" / "score.py"
TRANSFER_GENERATOR = ROOT / "research" / "mel-hear-025-transfer-bench" / "generate.py"


def canonical_json(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_python_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load required upstream module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _transfer_scorer():
    if not TRANSFER_SCORER.is_file():
        raise RuntimeError(f"missing MEL-HEAR-025 scorer: {TRANSFER_SCORER}")
    return _load_python_module(TRANSFER_SCORER, "mel_hear_025_transfer_score")


def _transfer_generator():
    if not TRANSFER_GENERATOR.is_file():
        raise RuntimeError(f"missing MEL-HEAR-025 generator: {TRANSFER_GENERATOR}")
    return _load_python_module(TRANSFER_GENERATOR, "mel_hear_025_transfer_generate")


def _safe_artifact(root: Path, ref: dict[str, Any], field: str) -> Path:
    if not isinstance(ref, dict):
        raise ValueError(f"{field} must be an artifact object")
    rel = ref.get("path")
    digest = ref.get("sha256")
    if (not isinstance(rel, str) or not rel or "\\" in rel
            or Path(rel).is_absolute() or ".." in Path(rel).parts):
        raise ValueError(f"{field} has an unsafe relative path")
    if not isinstance(digest, str) or len(digest) != 64 or any(
        ch not in "0123456789abcdef" for ch in digest
    ):
        raise ValueError(f"{field} has an invalid SHA-256")
    base = root.resolve()
    unresolved = base / rel
    if unresolved.is_symlink():
        raise ValueError(f"{field} may not be a symbolic link")
    resolved = unresolved.resolve()
    if base not in resolved.parents or not resolved.is_file():
        raise ValueError(f"{field} is missing or escapes the artifact root")
    if sha256_file(resolved) != digest:
        raise ValueError(f"{field} digest mismatch")
    return resolved


def _read_pcm16(path: Path, sample_rate_hz: int, duration_samples: int) -> list[float]:
    with wave.open(str(path), "rb") as stream:
        if (
            stream.getnchannels() != 1
            or stream.getsampwidth() != 2
            or stream.getframerate() != sample_rate_hz
            or stream.getnframes() != duration_samples
        ):
            raise ValueError(f"audio clock/format mismatch: {path.name}")
        raw = stream.readframes(stream.getnframes())
    if len(raw) != duration_samples * 2:
        raise ValueError(f"audio payload length mismatch: {path.name}")
    return [value / 32768.0 for (value,) in struct.iter_unpack("<h", raw)]


def _quantize_pcm16(value: float) -> float:
    clipped = max(-0.999969, min(0.999969, float(value)))
    return round(clipped * 32767.0) / 32768.0


def _write_pcm16(path: Path, samples: list[float], sample_rate_hz: int) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = bytearray()
    for sample in samples:
        clipped = max(-0.999969, min(0.999969, float(sample)))
        raw.extend(struct.pack("<h", round(clipped * 32767.0)))
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(sample_rate_hz)
        stream.writeframes(bytes(raw))
    return sha256_file(path)


def _rms(samples: list[float]) -> float:
    if not samples:
        return 0.0
    return math.sqrt(sum(value * value for value in samples) / len(samples))


def _find_output_set(base_manifest: dict[str, Any], output_set_id: str) -> tuple[
    dict[str, dict[str, Any]], str, str, list[str]
]:
    cases = [
        item for item in base_manifest["cases"]
        if item.get("query", {}).get("output_set_id") == output_set_id
    ]
    if not cases:
        raise ValueError(f"unknown base output set: {output_set_id}")
    first = cases[0]
    source_group = first["source_group_id"]
    mixture = first["artifacts"]["mixture"]["sha256"]
    roles = first["query"]["output_set_expected_target_roles"]
    expected_count = first["query"]["output_set_expected_target_count"]
    if len(cases) != expected_count or len(roles) != expected_count:
        raise ValueError("base output set is incomplete")
    role_map: dict[str, dict[str, Any]] = {}
    for item in cases:
        query = item["query"]
        role = query["target_role"]
        if (
            item["source_group_id"] != source_group
            or item["artifacts"]["mixture"]["sha256"] != mixture
            or query["output_set_expected_target_roles"] != roles
            or query["output_set_expected_target_count"] != expected_count
            or role in role_map
        ):
            raise ValueError("base output-set lineage/role map is inconsistent")
        role_map[role] = item
    if set(role_map) != set(roles) or list(roles) != list(ROLES):
        raise ValueError("base output set does not contain the canonical 12-role inventory")
    return role_map, source_group, mixture, list(roles)


def build_synthetic_fixture(
    base_artifact_root: Path,
    target_role: str = "piano",
    gain_factor: float = 0.5,
) -> dict[str, Any]:
    """Build one deterministic edit case over an existing MEL-HEAR-029 master."""
    base_root = base_artifact_root.resolve()
    base_path = base_root / "manifest.json"
    if not base_path.is_file():
        raise ValueError("base MEL-HEAR-025 manifest.json is missing")
    base_manifest = json.loads(base_path.read_text(encoding="utf-8"))
    transfer = _transfer_scorer()
    transfer.validate_manifest(base_manifest, base_root)
    if target_role not in ROLES:
        raise ValueError("unsupported target role")
    if not math.isfinite(gain_factor) or not 0.0 < gain_factor < 1.0:
        raise ValueError("v0 gain_factor must be finite and strictly between zero and one")

    output_set_id = "MEL025-12TARGET-OUTPUT-SET-001"
    role_map, source_group, mixture_sha, roles = _find_output_set(
        base_manifest, output_set_id
    )
    target_case = role_map[target_role]
    intervals = (
        target_case["reference"]["oracle_stem"]["intervals_samples"]
        or target_case["reference"]["estimated_stem"]["intervals_samples"]
    )
    if not intervals:
        raise ValueError("target role has no known edit support in the synthetic fixture")
    edit_interval = intervals[0]
    sample_rate = base_manifest["sample_rate_hz"]
    duration = base_manifest["duration_samples"]

    pre_refs = []
    post_refs = []
    pre_samples: dict[str, list[float]] = {}
    post_samples: dict[str, list[float]] = {}
    separator_receipts = []
    edit_ref = None

    for role in roles:
        item = role_map[role]
        source_ref = item["artifacts"]["estimated_stem"]
        source_path = _safe_artifact(base_root, source_ref, f"pre_edit_stem/{role}")
        samples = _read_pcm16(source_path, sample_rate, duration)
        pre_samples[role] = samples
        pre_refs.append({
            "role": role,
            "path": source_ref["path"],
            "sha256": source_ref["sha256"],
        })
        separator_receipts.append({
            "role": role,
            "provenance_kind": source_ref["provenance_kind"],
            "producer_sha256": source_ref["producer_sha256"],
            "configuration_sha256": source_ref["configuration_sha256"],
            "prompt_sha256": source_ref["prompt_sha256"],
        })

        if role == target_role:
            start, end = edit_interval
            edited = list(samples)
            for index in range(start, end):
                edited[index] = _quantize_pcm16(samples[index] * gain_factor)
            post_samples[role] = edited
            filename = f"MEL032-{target_role}-post-edit.wav"
            digest = _write_pcm16(base_root / filename, edited, sample_rate)
            edit_ref = {"role": role, "path": filename, "sha256": digest}
            post_refs.append(edit_ref)
        else:
            post_samples[role] = samples
            post_refs.append({
                "role": role,
                "path": source_ref["path"],
                "sha256": source_ref["sha256"],
            })

    remix = [
        sum(post_samples[role][index] for role in roles)
        for index in range(duration)
    ]
    remix_name = "MEL032-post-edit-remix.wav"
    remix_digest = _write_pcm16(base_root / remix_name, remix, sample_rate)

    operation = {
        "kind": "gain_scale",
        "target_role": target_role,
        "interval_samples": edit_interval,
        "gain_factor": gain_factor,
        "preserved_target_property": "event_presence",
        "minimum_post_edit_rms": 0.0001,
    }
    sidecar = {
        "schema_version": SCHEMA,
        "case_id": f"MEL032-{target_role}-gain-edit",
        "base_transfer_manifest_path": "manifest.json",
        "base_transfer_manifest_sha256": base_manifest["manifest_sha256"],
        "source_group_id": source_group,
        "output_set_id": output_set_id,
        "source_mixture_sha256": mixture_sha,
        "sample_rate_hz": sample_rate,
        "duration_samples": duration,
        "expected_target_roles": roles,
        "separator_receipts": separator_receipts,
        "pre_edit_stems": pre_refs,
        "edit_operation": operation,
        "protected_roles": [role for role in roles if role != target_role],
        "edit_request_sha256": sha256_bytes(canonical_json({
            "edit_operation": operation,
            "protected_roles": [role for role in roles if role != target_role],
        })),
        "post_edit_stems": post_refs,
        "post_edit_remix": {"role": "remix", "path": remix_name, "sha256": remix_digest},
        "edit_engine": {
            "kind": "synthetic_known_answer",
            "engine_sha256": sha256_bytes(b"mel-hear-032-gain-edit-engine-v0.1"),
            "configuration_sha256": sha256_bytes(canonical_json(operation)),
            "execution_receipt_sha256": sha256_bytes(
                b"mel-hear-032-synthetic-execution:" + base_manifest["manifest_sha256"].encode()
            ),
        },
        "query_identifiability": (
            "non_identified_in_declared_fixture"
            if target_case["reference"]["mixture"]["status"] == "ambiguous"
            else "identified_in_synthetic_fixture"
        ),
        "claim_scope": "synthetic_fixture_only",
    }
    sidecar["contract_sha256"] = sha256_bytes(
        canonical_json({key: value for key, value in sidecar.items() if key != "contract_sha256"})
    )
    (base_root / "stem-edit-contract.json").write_bytes(
        canonical_json(sidecar) + b"\n"
    )
    return sidecar


def audit_sidecar(sidecar: dict[str, Any], artifact_root: Path) -> dict[str, Any]:
    if sidecar.get("schema_version") != SCHEMA:
        raise ValueError("unsupported stem-edit contract schema")
    if sidecar.get("claim_scope") != "synthetic_fixture_only":
        raise ValueError("v0 only admits the declared synthetic fixture scope")
    contract_digest = sidecar.get("contract_sha256")
    unsigned = {key: value for key, value in sidecar.items() if key != "contract_sha256"}
    if contract_digest != sha256_bytes(canonical_json(unsigned)):
        raise ValueError("stem-edit contract digest mismatch")

    root = artifact_root.resolve()
    transfer = _transfer_scorer()
    base_ref = {
        "path": sidecar["base_transfer_manifest_path"],
        "sha256": sha256_file(root / sidecar["base_transfer_manifest_path"]),
    }
    base_path = _safe_artifact(root, base_ref, "base_transfer_manifest")
    base_manifest = json.loads(base_path.read_text(encoding="utf-8"))
    if base_manifest.get("manifest_sha256") != sidecar["base_transfer_manifest_sha256"]:
        raise ValueError("base transfer manifest identity mismatch")
    transfer.validate_manifest(base_manifest, root)

    role_map, source_group, mixture_sha, roles = _find_output_set(
        base_manifest, sidecar["output_set_id"]
    )
    if (
        sidecar["source_group_id"] != source_group
        or sidecar["source_mixture_sha256"] != mixture_sha
        or sidecar["expected_target_roles"] != roles
    ):
        raise ValueError("stem-edit source/output-set lineage mismatch")

    separator_receipts = sidecar.get("separator_receipts")
    if not isinstance(separator_receipts, list) or len(separator_receipts) != len(roles):
        raise ValueError("separator receipts must cover the complete 12-role output set")
    separator_by_role: dict[str, dict[str, Any]] = {}
    for receipt in separator_receipts:
        role = receipt.get("role")
        if role not in roles or role in separator_by_role:
            raise ValueError("separator receipt role inventory is invalid or duplicated")
        expected = role_map[role]["artifacts"]["estimated_stem"]
        if (
            receipt.get("provenance_kind") != expected.get("provenance_kind")
            or receipt.get("producer_sha256") != expected.get("producer_sha256")
            or receipt.get("configuration_sha256") != expected.get("configuration_sha256")
            or receipt.get("prompt_sha256") != expected.get("prompt_sha256")
        ):
            raise ValueError(f"separator receipt does not match exact upstream producer/config: {role}")
        for field in ("producer_sha256", "configuration_sha256", "prompt_sha256"):
            value = receipt.get(field)
            if not isinstance(value, str) or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
                raise ValueError(f"separator receipt has invalid {field}: {role}")
        separator_by_role[role] = receipt
    if set(separator_by_role) != set(roles):
        raise ValueError("separator receipts do not cover the exact 12-role inventory")

    pre_records = sidecar.get("pre_edit_stems")
    post_records = sidecar.get("post_edit_stems")
    if not isinstance(pre_records, list) or not isinstance(post_records, list):
        raise ValueError("pre/post stem inventories must be arrays")
    if len(pre_records) != 12 or len(post_records) != 12:
        raise ValueError("pre/post stem inventories must contain exactly 12 roles")

    def index_records(records: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
        indexed: dict[str, dict[str, Any]] = {}
        for record in records:
            role = record.get("role")
            if role not in roles or role in indexed:
                raise ValueError(f"{label} role inventory is invalid or duplicated")
            indexed[role] = record
        if set(indexed) != set(roles):
            raise ValueError(f"{label} role inventory is incomplete")
        return indexed

    pre = index_records(pre_records, "pre_edit")
    post = index_records(post_records, "post_edit")
    pre_samples: dict[str, list[float]] = {}
    post_samples: dict[str, list[float]] = {}
    for role in roles:
        expected = role_map[role]["artifacts"]["estimated_stem"]
        if (
            pre[role].get("path") != expected["path"]
            or pre[role].get("sha256") != expected["sha256"]
        ):
            raise ValueError(f"pre-edit {role} stem does not match exact base transfer output")
        pre_path = _safe_artifact(root, pre[role], f"pre_edit_stem/{role}")
        post_path = _safe_artifact(root, post[role], f"post_edit_stem/{role}")
        pre_samples[role] = _read_pcm16(pre_path, sidecar["sample_rate_hz"], sidecar["duration_samples"])
        post_samples[role] = _read_pcm16(post_path, sidecar["sample_rate_hz"], sidecar["duration_samples"])

    op = sidecar["edit_operation"]
    if op.get("kind") != "gain_scale":
        raise ValueError("v0 supports only gain_scale")
    target_role = op.get("target_role")
    if target_role not in roles:
        raise ValueError("edit target role is not in the declared output set")
    target_case = role_map[target_role]
    expected_protected = [role for role in roles if role != target_role]
    if sidecar.get("protected_roles") != expected_protected:
        raise ValueError("protected-role inventory must be exactly all non-target roles")

    interval = op.get("interval_samples")
    if (
        not isinstance(interval, list) or len(interval) != 2
        or not all(isinstance(value, int) for value in interval)
        or interval[0] < 0 or interval[1] <= interval[0]
        or interval[1] > sidecar["duration_samples"]
    ):
        raise ValueError("invalid edit interval")
    factor = op.get("gain_factor")
    if not isinstance(factor, (float, int)) or isinstance(factor, bool) or not math.isfinite(factor) or not 0.0 < factor < 1.0:
        raise ValueError("invalid gain factor")
    expected_request_digest = sha256_bytes(canonical_json({
        "edit_operation": op,
        "protected_roles": sidecar["protected_roles"],
    }))
    if sidecar.get("edit_request_sha256") != expected_request_digest:
        raise ValueError("edit request digest does not match the operation/protection contract")
    expected_intervals = target_case["reference"]["oracle_stem"]["intervals_samples"]
    if interval not in expected_intervals:
        raise ValueError("edit support is not aligned to a known target event interval")
    engine = sidecar.get("edit_engine")
    if not isinstance(engine, dict) or engine.get("kind") != "synthetic_known_answer":
        raise ValueError("v0 requires an explicit synthetic edit engine")
    for field in ("engine_sha256", "configuration_sha256", "execution_receipt_sha256"):
        value = engine.get(field)
        if not isinstance(value, str) or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
            raise ValueError(f"edit engine has invalid {field}")
    if engine["configuration_sha256"] != sha256_bytes(canonical_json(op)):
        raise ValueError("edit engine configuration does not match the declared operation")
    expected_engine_sha = sha256_bytes(b"mel-hear-032-gain-edit-engine-v0.1")
    expected_execution_sha = sha256_bytes(
        b"mel-hear-032-synthetic-execution:"
        + base_manifest["manifest_sha256"].encode()
    )
    if engine["engine_sha256"] != expected_engine_sha:
        raise ValueError("synthetic edit engine identity does not match the v0 known-answer engine")
    if engine["execution_receipt_sha256"] != expected_execution_sha:
        raise ValueError("synthetic edit execution receipt does not match the frozen base manifest")

    start, end = interval
    source = pre_samples[target_role]
    actual_target = post_samples[target_role]
    expected_target = list(source)
    for index in range(start, end):
        expected_target[index] = _quantize_pcm16(source[index] * factor)
    target_exact = actual_target == expected_target
    outside_unchanged = all(
        actual_target[index] == source[index]
        for index in list(range(0, start)) + list(range(end, len(source)))
    )
    pre_rms = _rms(source[start:end])
    post_rms = _rms(actual_target[start:end])
    observed_ratio = None if pre_rms == 0.0 else post_rms / pre_rms
    target_event_present = post_rms >= float(op["minimum_post_edit_rms"])
    target_pass = target_exact and outside_unchanged and target_event_present

    protected_results = []
    for role in expected_protected:
        unchanged = post_samples[role] == pre_samples[role]
        protected_results.append({"role": role, "unchanged_exact_pcm": unchanged})
    protected_pass = all(item["unchanged_exact_pcm"] for item in protected_results)

    expected_remix = [
        sum(post_samples[role][index] for role in roles)
        for index in range(sidecar["duration_samples"])
    ]
    remix_path = _safe_artifact(root, sidecar["post_edit_remix"], "post_edit_remix")
    actual_remix = _read_pcm16(
        remix_path, sidecar["sample_rate_hz"], sidecar["duration_samples"]
    )
    expected_quantized = [_quantize_pcm16(value) for value in expected_remix]
    remix_exact = actual_remix == expected_quantized

    identifiable = target_case["reference"]["mixture"]["status"] != "ambiguous"
    identifiability = (
        "identified_in_synthetic_fixture" if identifiable
        else "non_identified_in_declared_fixture"
    )
    if sidecar.get("query_identifiability") != identifiability:
        raise ValueError("declared query-identifiability state does not match the upstream reference")

    outcomes = {
        "target_edit": "PASS" if target_pass else "REJECT",
        "protected_stem_preservation": "PASS" if protected_pass else "REJECT",
        "remix_consistency": "PASS" if remix_exact else "REJECT",
        "query_identifiability": "PASS" if identifiable else "ABSTAIN",
    }
    if "REJECT" in outcomes.values():
        decision = "REJECT"
    elif "ABSTAIN" in outcomes.values():
        decision = "ABSTAIN"
    else:
        decision = "PASS"

    return {
        "schema_version": REPORT_SCHEMA,
        "case_id": sidecar["case_id"],
        "contract_sha256": contract_digest,
        "base_transfer_manifest_sha256": sidecar["base_transfer_manifest_sha256"],
        "source_group_id": source_group,
        "output_set_id": sidecar["output_set_id"],
        "target_role": target_role,
        "target_edit": {
            "decision": outcomes["target_edit"],
            "operation": "gain_scale",
            "interval_samples": interval,
            "expected_gain_factor": factor,
            "observed_rms_ratio": observed_ratio,
            "target_event_present_after_edit": target_event_present,
            "exact_expected_transform": target_exact,
            "outside_edit_support_unchanged": outside_unchanged,
        },
        "protected_stem_preservation": {
            "decision": outcomes["protected_stem_preservation"],
            "protected_role_count": len(expected_protected),
            "all_exactly_unchanged": protected_pass,
            "roles": protected_results,
        },
        "remix_consistency": {
            "decision": outcomes["remix_consistency"],
            "exact_sum_of_post_edit_stems": remix_exact,
        },
        "query_identifiability": {
            "decision": outcomes["query_identifiability"],
            "status": identifiability,
        },
        "component_outcomes": outcomes,
        "decision": decision,
        "claim_boundary": (
            "synthetic contract fixture only; exact PCM preservation is not a substitute "
            "for calibrated acoustic or human evidence; digests do not authenticate "
            "external provider execution, rights, or hidden model input"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-root", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--target-role", default="piano")
    args = parser.parse_args()
    artifact_root = (args.artifact_root or args.base_root).resolve()
    if args.create:
        build_synthetic_fixture(args.base_root, target_role=args.target_role)
    sidecar_path = artifact_root / "stem-edit-contract.json"
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    report = audit_sidecar(sidecar, artifact_root)
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
