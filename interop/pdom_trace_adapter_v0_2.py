#!/usr/bin/env python3
"""Trace adapter v0.2 adds explicit event-quality status mapping.

Quality state is source-declared and profile-mapped; it is not an independent
sensor-health validation or metrological/physical qualification.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any

from pdom_trace_adapter_v0_1 import AdapterError, normalize_trace_bytes as normalize_v01

QUALITY_STATES = {"good", "degraded", "stale", "invalid", "alarm", "unknown"}


def _path_value(doc: Any, path: str) -> Any:
    if not isinstance(path, str) or not path or any(not x for x in path.split(".")):
        raise AdapterError("quality_path_invalid")
    value = doc
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            raise AdapterError(f"quality_field_missing:{path}")
        value = value[part]
    return value


def normalize_trace_bytes(trace_bytes: bytes, profile_bytes: bytes) -> dict[str, Any]:
    receipt = normalize_v01(trace_bytes, profile_bytes)
    try:
        trace = json.loads(trace_bytes.decode("utf-8"))
        profile = json.loads(profile_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise AdapterError("trace_or_profile_invalid_json_utf8") from None
    context = profile.get("quality_context") if isinstance(profile, dict) else None
    if not isinstance(context, dict):
        raise AdapterError("quality_context_required_for_v0_2")
    for field in ("native_path", "mapping_ref", "code_map"):
        if field not in context:
            raise AdapterError(f"quality_context_field_missing:{field}")
    native_path, mapping_ref, code_map = context["native_path"], context["mapping_ref"], context["code_map"]
    if not isinstance(native_path, str) or not native_path or not isinstance(mapping_ref, str) or not mapping_ref:
        raise AdapterError("quality_context_identity_invalid")
    if not isinstance(code_map, dict) or not code_map:
        raise AdapterError("quality_code_map_must_be_nonempty_object")
    if any(not isinstance(code, str) or not code or not isinstance(state, str) or state not in QUALITY_STATES for code, state in code_map.items()):
        raise AdapterError("quality_code_map_entry_invalid")
    native_code = _path_value(trace, native_path)
    if not isinstance(native_code, str) or not native_code:
        raise AdapterError("quality_native_code_invalid")
    mapped_state = code_map.get(native_code, "unknown")
    receipt["receipt_version"] = "0.2"
    receipt["source_quality"] = {
        "native_path": native_path,
        "native_code": native_code,
        "mapped_state": mapped_state,
        "mapping_ref": mapping_ref,
        "mapping_status": "declared_exact_code_mapping_not_independently_verified",
    }
    for reading in receipt["normalized_readings"]:
        reading["event_quality_state"] = mapped_state
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        receipt = normalize_trace_bytes(args.trace.read_bytes(), args.profile.read_bytes())
    except (OSError, AdapterError) as exc:
        print(json.dumps({"disposition": "BLOCKED", "reason": str(exc)}, indent=2))
        return 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"disposition": "NORMALIZED_NOT_QUALIFIED", "source_quality": receipt["source_quality"]["mapped_state"], "receipt": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
