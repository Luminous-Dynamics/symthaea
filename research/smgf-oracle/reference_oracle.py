#!/usr/bin/env python3
"""SMGF-CEF synthetic reference oracle (research-only, stdlib-only).

This deterministic contract oracle separates event association from evidence
independence. A positive association verdict means supplied time/space evidence
is consistent with a common-source event hypothesis; it does not prove
physical causality. Shared acquisition lineage limits corroboration weight but
does not, by itself, establish that two observations refer to different events.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

ASSOCIATION_LABELS = ("supports_common_cause", "distinct_event", "abstain")
DEPENDENCE_LABELS = ("independent", "dependent", "unknown")
NANO = 1_000_000_000
I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1


def _integer(value: Any, name: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if not I64_MIN <= value <= I64_MAX:
        raise ValueError(f"{name} is outside signed 64-bit range")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _round_div_nearest(numerator: int, denominator: int) -> int:
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    sign = -1 if numerator < 0 else 1
    absolute = abs(numerator)
    return sign * ((absolute + denominator // 2) // denominator)


def _ceil_div_nonnegative(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def _normalize_time(observation: dict[str, Any]) -> tuple[int, int, int, int] | None:
    """Return mapped start/end plus endpoint uncertainties, or None if unmappable."""
    raw = observation["time"]
    start = _integer(raw["start_ns"], "time.start_ns")
    end = _integer(raw["end_ns"], "time.end_ns")
    measurement_u = _integer(raw["uncertainty_ns"], "time.uncertainty_ns", 0)
    if start > end:
        raise ValueError("time.start_ns must be <= time.end_ns")

    domain = raw["domain"]
    reference = raw["reference"]
    if not isinstance(domain, str) or not domain or not isinstance(reference, str) or not reference:
        raise ValueError("clock domain/reference must be non-empty strings")

    if domain == reference:
        return start, end, measurement_u, measurement_u

    transform = raw.get("transform")
    if not isinstance(transform, dict):
        return None
    if transform.get("domain") != domain or transform.get("reference") != reference:
        return None

    offset = _integer(transform["offset_ns"], "transform.offset_ns")
    anchor = _integer(transform["anchor_local_ns"], "transform.anchor_local_ns")
    drift = _integer(transform["drift_ppb"], "transform.drift_ppb")
    drift_u = _integer(transform["drift_uncertainty_ppb"], "transform.drift_uncertainty_ppb", 0)
    offset_u = _integer(transform["offset_uncertainty_ns"], "transform.offset_uncertainty_ns", 0)
    valid_from = _integer(transform["valid_from_ns"], "transform.valid_from_ns")
    valid_to = _integer(transform["valid_to_ns"], "transform.valid_to_ns")
    if valid_from > valid_to or start < valid_from or end > valid_to:
        return None

    def convert(local_ns: int) -> tuple[int, int] | None:
        delta = local_ns - anchor
        correction = _round_div_nearest(delta * drift, NANO)
        mapped = local_ns + offset + correction
        uncertainty = measurement_u + offset_u + _ceil_div_nonnegative(abs(delta) * drift_u, NANO)
        if not I64_MIN <= mapped <= I64_MAX or uncertainty > I64_MAX:
            return None
        return mapped, uncertainty

    converted_start = convert(start)
    converted_end = convert(end)
    if converted_start is None or converted_end is None:
        return None
    mapped_start, uncertainty_start = converted_start
    mapped_end, uncertainty_end = converted_end
    if mapped_start > mapped_end:
        return None
    return mapped_start, mapped_end, uncertainty_start, uncertainty_end


def _time_relation(a: dict[str, Any], b: dict[str, Any]) -> str:
    ta = _normalize_time(a)
    tb = _normalize_time(b)
    if ta is None or tb is None:
        return "unknown"

    a_start, a_end, a_start_u, a_end_u = ta
    b_start, b_end, b_start_u, b_end_u = tb
    a_possible = (a_start - a_start_u, a_end + a_end_u)
    b_possible = (b_start - b_start_u, b_end + b_end_u)
    if max(a_possible[0], b_possible[0]) > min(a_possible[1], b_possible[1]):
        return "disjoint"

    a_certain = (a_start + a_start_u, a_end - a_end_u)
    b_certain = (b_start + b_start_u, b_end - b_end_u)
    if a_certain[0] <= a_certain[1] and b_certain[0] <= b_certain[1]:
        if max(a_certain[0], b_certain[0]) <= min(a_certain[1], b_certain[1]):
            return "certain_overlap"
    return "possible_only"


def _space_relation(a: dict[str, Any], b: dict[str, Any]) -> str:
    pa = a.get("position")
    pb = b.get("position")
    if not isinstance(pa, dict) or not isinstance(pb, dict):
        return "unknown"
    if not pa.get("calibrated", False) or not pb.get("calibrated", False):
        return "unknown"
    if not isinstance(pa.get("frame"), str) or pa["frame"] != pb.get("frame"):
        return "unknown"

    ax = _integer(pa["x_mm"], "position.x_mm")
    ay = _integer(pa["y_mm"], "position.y_mm")
    bx = _integer(pb["x_mm"], "position.x_mm")
    by = _integer(pb["y_mm"], "position.y_mm")
    ar = _integer(pa["radius_mm"], "position.radius_mm", 0)
    br = _integer(pb["radius_mm"], "position.radius_mm", 0)
    dx = ax - bx
    dy = ay - by
    radius = ar + br
    return "overlap" if dx * dx + dy * dy <= radius * radius else "disjoint"


def _evidence_dependence(a: dict[str, Any], b: dict[str, Any]) -> str:
    roots_a = a.get("roots")
    roots_b = b.get("roots")
    if not isinstance(roots_a, list) or not isinstance(roots_b, list):
        return "unknown"
    if not roots_a or not roots_b or any(not isinstance(x, str) or not x for x in roots_a + roots_b):
        return "unknown"
    return "dependent" if set(roots_a).intersection(roots_b) else "independent"


def _association(a: dict[str, Any], b: dict[str, Any], *, check_space: bool) -> tuple[str, list[str]]:
    time_result = _time_relation(a, b)
    if time_result == "unknown":
        return "abstain", ["clock_unmapped_or_invalid"]
    if time_result == "disjoint":
        return "distinct_event", ["temporal_support_disjoint"]

    if check_space:
        space_result = _space_relation(a, b)
        if space_result == "unknown":
            return "abstain", ["spatial_frame_or_calibration_unknown"]
        if space_result == "disjoint":
            return "distinct_event", ["spatial_support_disjoint"]

    if time_result != "certain_overlap":
        return "abstain", ["only_uncertainty_envelopes_overlap"]
    if check_space:
        return "supports_common_cause", ["certain_temporal_overlap", "overlapping_spatial_support"]
    return "supports_common_cause", ["certain_temporal_overlap", "space_not_checked"]


def assess_pair(a: dict[str, Any], b: dict[str, Any], *, use_lineage: bool = True) -> dict[str, Any]:
    """Assess event association and source dependence as orthogonal dimensions."""
    association, reasons = _association(a, b, check_space=True)
    actual_dependence = _evidence_dependence(a, b)
    predicted_dependence = actual_dependence if use_lineage else "independent"

    if association == "supports_common_cause" and predicted_dependence == "independent":
        fusion_policy = "eligible_independent_corroboration"
    elif association == "supports_common_cause" and predicted_dependence == "dependent":
        fusion_policy = "same_event_views_no_independent_increment"
        reasons.append("shared_acquisition_root")
    elif association == "distinct_event":
        fusion_policy = "keep_separate"
    else:
        fusion_policy = "abstain"

    return {
        "event_association": association,
        "evidence_dependence": predicted_dependence,
        "fusion_policy": fusion_policy,
        "reasons": reasons,
    }


def assess_time_only(a: dict[str, Any], b: dict[str, Any]) -> dict[str, str]:
    """Naive ablation: possible temporal overlap only; assumes independence."""
    relation = _time_relation(a, b)
    association = "abstain" if relation == "unknown" else (
        "distinct_event" if relation == "disjoint" else "supports_common_cause"
    )
    return {
        "event_association": association,
        "evidence_dependence": "independent",
        "fusion_policy": "eligible_independent_corroboration" if association == "supports_common_cause" else (
            "keep_separate" if association == "distinct_event" else "abstain"
        ),
        "reasons": ["time_only_ablation"],
    }


def evaluate(fixtures: dict[str, Any]) -> dict[str, Any]:
    cases = fixtures["cases"]
    outputs: dict[str, list[dict[str, Any]]] = {
        "B1_time_only": [], "A2_no_lineage": [], "B5_full_gate": []
    }
    for case in cases:
        a, b = case["a"], case["b"]
        outputs["B1_time_only"].append({
            "id": case["id"], "association_truth": case["truth"],
            "dependence_truth": case["dependence_truth"], "prediction": assess_time_only(a, b),
        })
        outputs["A2_no_lineage"].append({
            "id": case["id"], "association_truth": case["truth"],
            "dependence_truth": case["dependence_truth"],
            "prediction": assess_pair(a, b, use_lineage=False),
        })
        outputs["B5_full_gate"].append({
            "id": case["id"], "association_truth": case["truth"],
            "dependence_truth": case["dependence_truth"],
            "prediction": assess_pair(a, b, use_lineage=True),
        })

    metrics: dict[str, Any] = {}
    for model, rows in outputs.items():
        association_confusion = {
            truth: {pred: 0 for pred in ASSOCIATION_LABELS} for truth in ASSOCIATION_LABELS
        }
        dependence_confusion = {
            truth: {pred: 0 for pred in DEPENDENCE_LABELS} for truth in DEPENDENCE_LABELS
        }
        association_correct = dependence_correct = joint_correct = 0
        false_fusions = false_independence = missed_common_cause = abstentions = 0
        for row in rows:
            association_truth = row["association_truth"]
            dependence_truth = row["dependence_truth"]
            prediction = row["prediction"]
            association_pred = prediction["event_association"]
            dependence_pred = prediction["evidence_dependence"]
            association_confusion[association_truth][association_pred] += 1
            dependence_confusion[dependence_truth][dependence_pred] += 1
            association_ok = association_truth == association_pred
            dependence_ok = dependence_truth == dependence_pred
            association_correct += association_ok
            dependence_correct += dependence_ok
            joint_correct += association_ok and dependence_ok
            false_fusions += association_pred == "supports_common_cause" and association_truth != "supports_common_cause"
            false_independence += dependence_pred == "independent" and dependence_truth == "dependent"
            missed_common_cause += association_truth == "supports_common_cause" and association_pred != "supports_common_cause"
            abstentions += association_pred == "abstain"
        n = len(rows)
        metrics[model] = {
            "association_accuracy": association_correct / n if n else 0.0,
            "dependence_accuracy": dependence_correct / n if n else 0.0,
            "joint_accuracy": joint_correct / n if n else 0.0,
            "false_fusion_count": false_fusions,
            "false_independence_count": false_independence,
            "missed_common_cause_count": missed_common_cause,
            "abstention_count": abstentions,
            "association_confusion_matrix": association_confusion,
            "dependence_confusion_matrix": dependence_confusion,
        }

    return {"suite_id": fixtures["suite_id"], "case_count": len(cases), "models": metrics, "predictions": outputs}


def load_fixtures(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or not isinstance(data.get("cases"), list):
        raise ValueError("unsupported fixture schema")
    seen: set[str] = set()
    for case in data["cases"]:
        if not isinstance(case.get("id"), str) or not case["id"] or case["id"] in seen:
            raise ValueError("case ids must be unique non-empty strings")
        seen.add(case["id"])
        if case.get("truth") not in ASSOCIATION_LABELS:
            raise ValueError(f"invalid association truth label in {case['id']}")
        if case.get("dependence_truth") not in DEPENDENCE_LABELS:
            raise ValueError(f"invalid dependence truth label in {case['id']}")
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=Path(__file__).with_name("fixtures_v0_1.json"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    fixtures = load_fixtures(args.fixtures)
    report = evaluate(fixtures)
    report["fixture_sha256"] = hashlib.sha256(args.fixtures.read_bytes()).hexdigest()
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
