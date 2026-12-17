#!/usr/bin/env python3
"""Explicit-profile trace projection. No dose inference or process qualification."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


class AdapterError(ValueError):
    pass


KINDS = {"measured", "commanded", "calculated", "estimated", "unknown"}


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise AdapterError(f"duplicate_json_key:{key}")
        result[key] = value
    return result


def nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def get_path(document: Any, path: str) -> Any:
    if not nonempty(path) or any(not part for part in path.split(".")):
        raise AdapterError("native_path_invalid")
    value = document
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            raise AdapterError(f"native_field_missing:{path}")
        value = value[key]
    return value


def parse_time(value: Any, field: str) -> datetime:
    if not nonempty(value):
        raise AdapterError(f"timestamp_missing:{field}")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    except (TypeError, ValueError):
        raise AdapterError(f"timestamp_invalid:{field}") from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise AdapterError(f"timestamp_timezone_required:{field}")
    return parsed.astimezone(timezone.utc)


def leaf_paths(value: Any, prefix: str = "") -> list[str]:
    paths, stack = [], [(value, prefix)]
    while stack:
        item, path = stack.pop()
        if isinstance(item, dict) and item:
            for key, child in reversed(list(item.items())):
                stack.append((child, f"{path}.{key}" if path else str(key)))
        elif isinstance(item, list) and item:
            for index in range(len(item) - 1, -1, -1):
                stack.append((item[index], f"{path}[{index}]"))
        else:
            paths.append(path)
    return paths


def validate_profile(p: Any) -> None:
    required = ("profile_id", "profile_version", "source_id", "source_schema_version",
                "source_trace_ref", "adapter_version", "timestamp_path", "event_id_path",
                "identity_paths", "clock_sync", "mappings")
    if not isinstance(p, dict):
        raise AdapterError("profile_root_must_be_object")
    missing = [key for key in required if key not in p]
    if missing:
        raise AdapterError("profile_fields_missing:" + ",".join(missing))
    for key in required[:7]:
        if not nonempty(p[key]):
            raise AdapterError(f"profile_field_invalid:{key}")
    identity = p["identity_paths"]
    if not isinstance(identity, dict) or not identity:
        raise AdapterError("identity_paths_must_be_nonempty_object")
    if any(not nonempty(k) or not nonempty(v) for k, v in identity.items()):
        raise AdapterError("identity_path_entry_invalid")
    identity_paths = list(identity.values())
    if len(identity_paths) != len(set(identity_paths)):
        raise AdapterError("identity_native_paths_duplicated")
    if len({p["timestamp_path"], p["event_id_path"], *identity_paths}) != 2 + len(identity_paths):
        raise AdapterError("timestamp_event_identity_paths_must_be_distinct")
    clock = p["clock_sync"]
    if not isinstance(clock, dict) or not nonempty(clock.get("receipt_ref")):
        raise AdapterError("clock_sync_invalid")
    if not number(clock.get("utc_minus_source_clock_seconds")):
        raise AdapterError("clock_offset_invalid")
    if not number(clock.get("offset_uncertainty_seconds")) or clock["offset_uncertainty_seconds"] < 0:
        raise AdapterError("clock_offset_uncertainty_invalid")
    mappings = p["mappings"]
    if not isinstance(mappings, list) or not mappings:
        raise AdapterError("mappings_must_be_nonempty_array")
    seen = set()
    reserved = {p["timestamp_path"], p["event_id_path"], *identity_paths}
    for i, m in enumerate(mappings):
        if not isinstance(m, dict):
            raise AdapterError(f"mapping_{i}_must_be_object")
        for key in ("native_path", "quantity_id", "reading_kind", "native_unit", "canonical_unit",
                    "multiplier", "offset", "conversion_ref"):
            if key not in m:
                raise AdapterError(f"mapping_{i}_field_missing:{key}")
        path = m["native_path"]
        if not nonempty(path):
            raise AdapterError(f"mapping_{i}_native_path_invalid")
        if path in reserved:
            raise AdapterError(f"mapping_native_path_collides_with_identity_or_time:{path}")
        if path in seen:
            raise AdapterError(f"mapping_native_path_duplicated:{path}")
        seen.add(path)
        for key in ("quantity_id", "native_unit", "canonical_unit", "conversion_ref"):
            if not nonempty(m[key]):
                raise AdapterError(f"mapping_{i}_{key}_invalid")
        if not isinstance(m["reading_kind"], str) or m["reading_kind"] not in KINDS:
            raise AdapterError(f"reading_kind_invalid:{path}")
        if not number(m["multiplier"]) or m["multiplier"] == 0 or not number(m["offset"]):
            raise AdapterError(f"unit_conversion_invalid:{path}")
        u_path = m.get("uncertainty_path")
        if u_path is not None and not nonempty(u_path):
            raise AdapterError(f"uncertainty_path_invalid:{path}")
        c_u = m.get("conversion_uncertainty")
        if c_u is not None and (not number(c_u) or c_u < 0):
            raise AdapterError(f"conversion_uncertainty_invalid:{path}")
        units = {m["native_unit"].lower(), m["canonical_unit"].lower()}
        if any("/min" in x for x in units) and any(x in " ".join(units) for x in ("l/min", "ml/min", "m3/min")):
            basis = m.get("volume_basis")
            basis_kind = basis.get("basis") if isinstance(basis, dict) else None
            if not isinstance(basis_kind, str) or basis_kind not in {"actual_at_meter", "standard_at_reference_conditions"}:
                raise AdapterError(f"volumetric_flow_basis_required:{path}")
            if basis_kind == "actual_at_meter" and not nonempty(basis.get("meter_location_ref")):
                raise AdapterError(f"actual_flow_meter_location_required:{path}")
            if basis_kind == "standard_at_reference_conditions":
                if not number(basis.get("reference_temperature_k")) or not number(basis.get("reference_pressure_pa")):
                    raise AdapterError(f"standard_flow_reference_conditions_required:{path}")


def normalize_trace_bytes(trace_bytes: bytes, profile_bytes: bytes) -> dict[str, Any]:
    try:
        trace = json.loads(trace_bytes.decode("utf-8"), object_pairs_hook=unique_object)
        profile = json.loads(profile_bytes.decode("utf-8"), object_pairs_hook=unique_object)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise AdapterError("trace_or_profile_invalid_json_utf8") from None
    if not isinstance(trace, dict):
        raise AdapterError("trace_root_must_be_object")
    validate_profile(profile)
    src_time = parse_time(get_path(trace, profile["timestamp_path"]), profile["timestamp_path"])
    event_id = get_path(trace, profile["event_id_path"])
    if not nonempty(event_id):
        raise AdapterError("source_event_id_missing_or_invalid")
    identities = {}
    for key, path in profile["identity_paths"].items():
        value = get_path(trace, path)
        if not nonempty(value):
            raise AdapterError(f"source_identity_value_missing_or_invalid:{key}")
        identities[key] = {"native_path": path, "value": value}
    clock = profile["clock_sync"]
    try:
        corrected = src_time + timedelta(seconds=float(clock["utc_minus_source_clock_seconds"]))
    except OverflowError:
        raise AdapterError("corrected_timestamp_out_of_range") from None
    consumed = {profile["timestamp_path"], profile["event_id_path"], *profile["identity_paths"].values()}
    readings = []
    for m in profile["mappings"]:
        path = m["native_path"]
        consumed.add(path)
        raw = get_path(trace, path)
        if not number(raw):
            raise AdapterError(f"native_value_not_finite_number:{path}")
        value = float(raw) * float(m["multiplier"]) + float(m["offset"])
        if not math.isfinite(value):
            raise AdapterError(f"converted_value_not_finite:{path}")
        unc_path = m.get("uncertainty_path")
        native_unc, canonical_unc = None, None
        if unc_path:
            consumed.add(unc_path)
            native_unc = get_path(trace, unc_path)
            if not number(native_unc) or native_unc < 0:
                raise AdapterError(f"native_uncertainty_invalid:{path}")
            canonical_unc = math.hypot(abs(float(m["multiplier"])) * float(native_unc),
                                       float(m.get("conversion_uncertainty", 0.0)))
            if not math.isfinite(canonical_unc):
                raise AdapterError(f"canonical_uncertainty_not_finite:{path}")
        readings.append({
            "native_path": path, "quantity_id": m["quantity_id"],
            "reading_kind": m["reading_kind"], "is_measurement": m["reading_kind"] == "measured",
            "native_value": float(raw), "native_unit": m["native_unit"],
            "converted_value": value, "canonical_unit": m["canonical_unit"],
            "volume_basis": m.get("volume_basis"),
            "native_uncertainty": float(native_unc) if native_unc is not None else None,
            "canonical_uncertainty": canonical_unc,
            "uncertainty_status": "reported_and_converted" if native_unc is not None else "not_reported",
            "conversion_ref": m["conversion_ref"],
            "sensor_context_ref": m.get("sensor_context_ref"),
            "calibration_ref": m.get("calibration_ref")
        })
    return {
        "receipt_version": "0.1",
        "profile_id": profile["profile_id"], "profile_version": profile["profile_version"],
        "source_id": profile["source_id"], "source_schema_version": profile["source_schema_version"],
        "source_trace_ref": profile["source_trace_ref"], "source_event_id": event_id,
        "source_identity": identities, "adapter_version": profile["adapter_version"],
        "source_native_trace_sha256": hashlib.sha256(trace_bytes).hexdigest(),
        "adapter_profile_sha256": hashlib.sha256(profile_bytes).hexdigest(),
        "source_native_trace_preserved_by_reference": True,
        "conversion_validation_status": "declared_mapping_not_independently_verified",
        "source_timestamp_utc": src_time.isoformat().replace("+00:00", "Z"),
        "corrected_timestamp_utc": corrected.isoformat().replace("+00:00", "Z"),
        "clock_sync_receipt_ref": clock["receipt_ref"],
        "utc_minus_source_clock_seconds": float(clock["utc_minus_source_clock_seconds"]),
        "clock_offset_uncertainty_seconds": float(clock["offset_uncertainty_seconds"]),
        "normalized_readings": readings,
        "unmapped_native_leaf_paths": sorted(x for x in leaf_paths(trace) if x not in consumed),
        "claim_ceiling": "telemetry_normalization_only_not_dose_or_qualification"
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = normalize_trace_bytes(args.trace.read_bytes(), args.profile.read_bytes())
    except (OSError, AdapterError) as exc:
        print(json.dumps({"disposition": "BLOCKED", "reason": str(exc)}, indent=2))
        return 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"disposition": "NORMALIZED_NOT_QUALIFIED", "receipt": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
