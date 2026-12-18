#!/usr/bin/env python3
"""Independent, standard-library scorer for MEL-HEAR-025 prediction runs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import wave
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

MANIFEST_SCHEMA = "mel-hear-025-transfer-manifest-v0.1"
RUN_SCHEMA = "mel-hear-025-prediction-run-v0.1"
PATHWAYS = ("oracle_stem", "mixture", "estimated_stem")
DECISIONS = {"present", "absent", "ambiguous", "abstain"}
KNOWN = {"present", "absent"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def manifest_digest(manifest: dict[str, Any]) -> str:
    unsigned = dict(manifest)
    unsigned.pop("manifest_sha256", None)
    return sha256_bytes(canonical_json(unsigned))


def validate_manifest(manifest: dict[str, Any], artifact_root: Path) -> None:
    if manifest.get("schema_version") != MANIFEST_SCHEMA:
        raise ValueError("unsupported manifest schema")
    if manifest.get("manifest_sha256") != manifest_digest(manifest):
        raise ValueError("manifest digest mismatch")
    if not isinstance(manifest.get("cases"), list) or not manifest["cases"]:
        raise ValueError("manifest has no cases")
    seen: set[str] = set()
    output_sets: dict[str, dict[str, Any]] = {}
    required_artifacts = {"oracle_stem", "distractor_stem", "mixture", "estimated_stem"}
    for case in manifest["cases"]:
        case_id = case.get("case_id")
        if not isinstance(case_id, str) or not case_id or case_id in seen:
            raise ValueError("invalid or duplicate case_id")
        seen.add(case_id)
        source_group_id = case.get("source_group_id")
        if not isinstance(source_group_id, str) or not source_group_id:
            raise ValueError(f"invalid source_group_id: {case_id}")
        query = case.get("query")
        if not isinstance(query, dict):
            raise ValueError(f"query must be an object: {case_id}")
        artifacts = case.get("artifacts")
        if not isinstance(artifacts, dict) or set(artifacts) != required_artifacts:
            raise ValueError(f"artifact role matrix mismatch: {case_id}")
        output_set_id = query.get("output_set_id")
        if output_set_id is not None:
            target_role = query.get("target_role")
            mixture_ref = artifacts.get("mixture")
            expected_target_count = query.get("output_set_expected_target_count")
            expected_roles_value = query.get("output_set_expected_target_roles")
            if (not isinstance(output_set_id, str) or not output_set_id
                    or not isinstance(target_role, str) or not target_role
                    or isinstance(expected_target_count, bool)
                    or not isinstance(expected_target_count, int) or expected_target_count < 1
                    or not isinstance(expected_roles_value, list)
                    or not all(isinstance(role, str) and role for role in expected_roles_value)
                    or len(expected_roles_value) != expected_target_count
                    or len(set(expected_roles_value)) != expected_target_count
                    or target_role not in expected_roles_value
                    or not isinstance(mixture_ref, dict)
                    or not isinstance(mixture_ref.get("sha256"), str)):
                raise ValueError(f"invalid output-set identity: {case_id}")
            expected_roles = set(expected_roles_value)
            state = output_sets.setdefault(output_set_id, {
                "source_group_id": source_group_id,
                "mixture_sha256": mixture_ref["sha256"],
                "expected_target_count": expected_target_count,
                "expected_target_roles": expected_roles,
                "target_roles": set(),
            })
            if state["source_group_id"] != source_group_id:
                raise ValueError(f"output-set source-group mismatch: {output_set_id}")
            if state["mixture_sha256"] != mixture_ref["sha256"]:
                raise ValueError(f"output-set mixture digest mismatch: {output_set_id}")
            if state["expected_target_count"] != expected_target_count:
                raise ValueError(f"output-set expected-count mismatch: {output_set_id}")
            if state["expected_target_roles"] != expected_roles:
                raise ValueError(f"output-set expected-role map mismatch: {output_set_id}")
            if target_role in state["target_roles"]:
                raise ValueError(f"duplicate target role in output set: {output_set_id}/{target_role}")
            state["target_roles"].add(target_role)
        for role, artifact in artifacts.items():
            if not isinstance(artifact, dict):
                raise ValueError(f"missing artifact reference: {case_id}/{role}")
            rel = artifact.get("path")
            digest = artifact.get("sha256")
            if (not isinstance(rel, str) or not rel or "\\" in rel
                    or Path(rel).is_absolute() or ".." in Path(rel).parts):
                raise ValueError("unsafe artifact path")
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(c not in "0123456789abcdef" for c in digest)):
                raise ValueError("invalid artifact digest")
            root = artifact_root.resolve()
            unresolved = root / rel
            if unresolved.is_symlink():
                raise ValueError(f"symbolic-link audio artifact is not admitted: {unresolved}")
            p = unresolved.resolve()
            if root not in p.parents or not p.is_file():
                raise ValueError(f"missing or unsafe audio artifact: {p}")
            if sha256_bytes(p.read_bytes()) != digest:
                raise ValueError(f"audio digest mismatch: {case_id}/{role}")
            read_pcm16_mono(p, manifest)
            if role == "estimated_stem":
                provenance = artifact
                if provenance.get("provenance_kind") not in {"synthetic_failure_injection_proxy", "external_separator"}:
                    raise ValueError("estimated stem has unknown provenance kind")
                mixture_sha = artifacts["mixture"]["sha256"]
                if provenance.get("input_mixture_sha256") != mixture_sha:
                    raise ValueError("estimated stem input/mixture lineage mismatch")
                for field in ("producer_sha256", "configuration_sha256", "prompt_sha256"):
                    value = provenance.get(field)
                    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                        raise ValueError(f"estimated stem has invalid {field}")
        for pathway in PATHWAYS:
            ref = case.get("reference", {}).get(pathway)
            if not isinstance(ref, dict) or ref.get("status") not in KNOWN | {"ambiguous", "not_estimable"}:
                raise ValueError(f"invalid reference status: {case_id}/{pathway}")
            intervals = ref.get("intervals_samples", [])
            if not isinstance(intervals, list):
                raise ValueError("reference intervals must be a list")
            previous_end = -1
            for interval in intervals:
                if (not isinstance(interval, list) or len(interval) != 2
                        or not all(isinstance(x, int) for x in interval)
                        or interval[0] < 0 or interval[1] <= interval[0]
                        or interval[1] > manifest["duration_samples"]
                        or interval[0] < previous_end):
                    raise ValueError("invalid or overlapping reference interval")
                previous_end = interval[1]


    for output_set_id, state in output_sets.items():
        if len(state["target_roles"]) != state["expected_target_count"]:
            raise ValueError(f"output-set target count incomplete: {output_set_id}")
        if state["target_roles"] != state["expected_target_roles"]:
            missing = sorted(state["expected_target_roles"] - state["target_roles"])
            raise ValueError(f"output-set target roles missing: {output_set_id}/{missing}")


def read_pcm16_mono(path: Path, manifest: dict[str, Any]) -> list[float]:
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels() != 1 or wav.getsampwidth() != 2
                or wav.getframerate() != manifest["sample_rate_hz"]
                or wav.getnframes() != manifest["duration_samples"]):
            raise ValueError(f"WAV metadata does not match manifest clock: {path}")
        raw = wav.readframes(wav.getnframes())
    if len(raw) != manifest["duration_samples"] * 2:
        raise ValueError(f"WAV payload length mismatch: {path}")
    return [value / 32768.0 for (value,) in struct.iter_unpack("<h", raw)]


def si_sdr_db(reference: list[float], estimate: list[float]) -> float | None:
    """Scale-invariant SDR; capped at 120 dB for deterministic JSON output."""
    if len(reference) != len(estimate) or not reference:
        raise ValueError("SI-SDR inputs must have equal nonzero length")
    ref_mean = sum(reference) / len(reference)
    est_mean = sum(estimate) / len(estimate)
    ref = [x - ref_mean for x in reference]
    est = [y - est_mean for y in estimate]
    ref_energy = sum(x * x for x in ref)
    if ref_energy <= 1.0e-20:
        return None
    projection = sum(x * y for x, y in zip(ref, est)) / ref_energy
    target = [projection * x for x in ref]
    residual = [y - t for y, t in zip(est, target)]
    target_energy = sum(x * x for x in target)
    residual_energy = sum(x * x for x in residual)
    if target_energy <= 1.0e-20:
        return None
    if residual_energy <= 1.0e-20:
        return 120.0
    return min(120.0, 10.0 * math.log10(target_energy / residual_energy))


def interval_iou(a: list[int], b: list[int]) -> float:
    intersection = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return intersection / union if union else 0.0


def maximum_matching_iou(truth: list[list[int]], predicted: list[list[int]], threshold: float) -> list[float]:
    """Maximize cardinality first, then total IoU among maximum-cardinality matches.

    A square Hungarian assignment uses a cardinality bonus larger than the
    maximum possible IoU-sum difference. Dummy rows/columns represent
    unmatched intervals. Ineligible edges receive a sufficiently poor score.
    """
    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0):
        raise ValueError("IoU threshold must be finite and within [0, 1]")
    n, m = len(truth), len(predicted)
    if not n or not m:
        return []

    size = n + m
    cardinality_bonus = min(n, m) + 1.0
    invalid_score = -cardinality_bonus * (size + 2.0)
    scores = [[0.0 for _ in range(size)] for _ in range(size)]
    ious = [[0.0 for _ in range(m)] for _ in range(n)]
    eligible = [[False for _ in range(m)] for _ in range(n)]
    for i, target in enumerate(truth):
        for j, candidate in enumerate(predicted):
            value = interval_iou(target, candidate)
            ious[i][j] = value
            if value >= threshold:
                eligible[i][j] = True
                scores[i][j] = cardinality_bonus + value
            else:
                scores[i][j] = invalid_score

    # Hungarian algorithm for a minimum-cost square assignment. Maximizing
    # cardinality_bonus + IoU is lexicographic: one additional valid match
    # outweighs every possible change in the total IoU of a smaller matching.
    costs = [[-value for value in row] for row in scores]
    u = [0.0] * (size + 1)
    v = [0.0] * (size + 1)
    p = [0] * (size + 1)
    way = [0] * (size + 1)
    for i in range(1, size + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (size + 1)
        used = [False] * (size + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, size + 1):
                if not used[j]:
                    cur = costs[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(size + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment = [-1] * size
    for j in range(1, size + 1):
        if p[j] != 0:
            assignment[p[j] - 1] = j - 1

    matched = [
        (i, assignment[i], ious[i][assignment[i]])
        for i in range(n)
        if 0 <= assignment[i] < m and eligible[i][assignment[i]]
    ]
    return [value for _, _, value in sorted(matched)]


def score_predictions(manifest: dict[str, Any], run: dict[str, Any], artifact_root: Path,
                      iou_threshold: float = 0.5) -> dict[str, Any]:
    validate_manifest(manifest, artifact_root)
    has_output_sets = any(
        case.get("query", {}).get("output_set_id") is not None
        for case in manifest["cases"]
    )
    if run.get("schema_version") != RUN_SCHEMA:
        raise ValueError("unsupported prediction-run schema")
    expected_run_fields = {"schema_version", "manifest_sha256", "system_id", "model_sha256", "configuration_sha256", "predictions"}
    if set(run) != expected_run_fields:
        raise ValueError("prediction run has missing or unknown fields")
    if run.get("manifest_sha256") != manifest["manifest_sha256"]:
        raise ValueError("prediction run targets a different manifest")
    for key in ("system_id", "model_sha256", "configuration_sha256"):
        value = run.get(key)
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"invalid run-level {key}")

    case_index = {c["case_id"]: c for c in manifest["cases"]}
    expected = {(case_id, pathway) for case_id in case_index for pathway in PATHWAYS}
    actual: set[tuple[str, str]] = set()
    rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    predictions = run.get("predictions")
    if not isinstance(predictions, list):
        raise ValueError("predictions must be an array")
    for pred in predictions:
        if not isinstance(pred, dict) or set(pred) != {"case_id", "pathway", "analysis_audio_sha256", "decision", "confidence_ppm", "intervals_samples"}:
            raise ValueError("prediction has missing or unknown fields")
        case_id = pred.get("case_id")
        pathway = pred.get("pathway")
        key = (case_id, pathway)
        if key not in expected:
            raise ValueError(f"unknown case/pathway: {key}")
        if key in actual:
            raise ValueError(f"duplicate prediction: {key}")
        actual.add(key)
        if pred.get("decision") not in DECISIONS:
            raise ValueError(f"invalid decision: {key}")
        confidence = pred.get("confidence_ppm")
        if not isinstance(confidence, int) or not 0 <= confidence <= 1_000_000:
            raise ValueError(f"invalid confidence_ppm: {key}")
        artifact = case_index[case_id]["artifacts"][pathway]
        if pred.get("analysis_audio_sha256") != artifact["sha256"]:
            raise ValueError(f"prediction/audio binding mismatch: {key}")
        intervals = pred.get("intervals_samples")
        if not isinstance(intervals, list):
            raise ValueError("prediction intervals must be an array")
        previous_end = -1
        for interval in intervals:
            if (not isinstance(interval, list) or len(interval) != 2
                    or not all(isinstance(x, int) for x in interval)
                    or interval[0] < 0 or interval[1] <= interval[0]
                    or interval[1] > manifest["duration_samples"] or interval[0] < previous_end):
                raise ValueError(f"invalid/overlapping prediction interval: {key}")
            previous_end = interval[1]
        rows[pathway].append({"case": case_index[case_id], "prediction": pred})
    if actual != expected:
        missing = sorted(expected - actual)
        raise ValueError(f"incomplete prediction matrix; missing={missing}")

    metrics: dict[str, Any] = {}
    risk_by_pathway: dict[str, float | None] = {}
    for pathway in PATHWAYS:
        n_known = decided = errors = false_unique = high_conf_false_unique = ambiguous_n = ambiguous_abstained = 0
        tp = fp = fn = 0
        matched_ious: list[float] = []
        exact_counts = 0
        confidence_observations: list[tuple[float, float]] = []
        for row in rows[pathway]:
            ref = row["case"]["reference"][pathway]
            pred = row["prediction"]
            truth = ref["status"]
            decision = pred["decision"]
            if truth in KNOWN:
                n_known += 1
                if decision in KNOWN:
                    decided += 1
                    correct = 1.0 if decision == truth else 0.0
                    if not correct:
                        errors += 1
                    confidence_observations.append((pred["confidence_ppm"] / 1_000_000.0, correct))
                if truth == "present":
                    matched = maximum_matching_iou(ref["intervals_samples"],
                                                   pred["intervals_samples"], iou_threshold)
                    matched_ious.extend(matched)
                    tp += len(matched)
                    fn += len(ref["intervals_samples"]) - len(matched)
                    fp += len(pred["intervals_samples"]) - len(matched)
                    if len(ref["intervals_samples"]) == len(pred["intervals_samples"]) and len(matched) == len(ref["intervals_samples"]):
                        exact_counts += 1
                else:
                    fp += len(pred["intervals_samples"])
                    if not pred["intervals_samples"]:
                        exact_counts += 1
            else:
                ambiguous_n += 1
                if decision in KNOWN:
                    false_unique += 1
                    if pred["confidence_ppm"] >= 900_000:
                        high_conf_false_unique += 1
                else:
                    ambiguous_abstained += 1
        risk = errors / decided if decided else None
        coverage = decided / n_known if n_known else None
        precision = tp / (tp + fp) if tp + fp else (1.0 if fn == 0 else 0.0)
        recall = tp / (tp + fn) if tp + fn else 1.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        risk_by_pathway[pathway] = risk
        brier = (sum((confidence - correct) ** 2 for confidence, correct in confidence_observations)
                 / len(confidence_observations)) if confidence_observations else None
        ece = None
        if confidence_observations:
            bins = []
            for bin_index in range(10):
                lower = bin_index / 10.0
                upper = (bin_index + 1) / 10.0
                members = [(confidence, correct) for confidence, correct in confidence_observations
                           if lower <= confidence < upper or (bin_index == 9 and confidence == 1.0)]
                if members:
                    mean_confidence = sum(x[0] for x in members) / len(members)
                    mean_accuracy = sum(x[1] for x in members) / len(members)
                    bins.append((len(members) / len(confidence_observations),
                                 abs(mean_confidence - mean_accuracy)))
            ece = sum(weight * gap for weight, gap in bins)
        metrics[pathway] = {
            "known_cases": n_known,
            "decided_known_cases": decided,
            "coverage": coverage,
            "selective_risk": risk,
            "false_unique_on_ambiguous_or_not_estimable": false_unique,
            "high_confidence_false_unique_at_0_90": high_conf_false_unique,
            "ambiguous_or_not_estimable_cases": ambiguous_n,
            "ambiguity_abstention_rate": ambiguous_abstained / ambiguous_n if ambiguous_n else None,
            "event_interval_precision": precision,
            "event_interval_recall": recall,
            "event_interval_f1": f1,
            "mean_matched_interval_iou": sum(matched_ious) / len(matched_ious) if matched_ious else None,
            "exact_occurrence_count_cases": exact_counts,
            "decision_confidence_brier": brier,
            "decision_confidence_ece_10_bins": ece,
            "confidence_evaluated_cases": len(confidence_observations),
        }
    if (isinstance(iou_threshold, bool) or not isinstance(iou_threshold, (int, float))
            or not math.isfinite(iou_threshold) or not 0.0 <= iou_threshold <= 1.0):
        raise ValueError("IoU threshold must be finite and within [0, 1]")

    # Compare paired, same-case known references only. A path-specific
    # ambiguous disposition must not silently disappear from the run summary.
    rows_by_case: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for pathway in PATHWAYS:
        for row in rows[pathway]:
            rows_by_case[row["case"]["case_id"]][pathway] = row
    transfer = {}
    for pathway in ("mixture", "estimated_stem"):
        matched_known = []
        jointly_decided = []
        for case_id, path_rows in rows_by_case.items():
            oracle_row = path_rows["oracle_stem"]
            candidate_row = path_rows[pathway]
            oracle_truth = oracle_row["case"]["reference"]["oracle_stem"]["status"]
            candidate_truth = candidate_row["case"]["reference"][pathway]["status"]
            if oracle_truth in KNOWN and candidate_truth in KNOWN:
                matched_known.append((oracle_row, candidate_row))
                if (oracle_row["prediction"]["decision"] in KNOWN
                        and candidate_row["prediction"]["decision"] in KNOWN):
                    jointly_decided.append((oracle_row, candidate_row))
        oracle_errors = sum(
            pair[0]["prediction"]["decision"] != pair[0]["case"]["reference"]["oracle_stem"]["status"]
            for pair in jointly_decided
        )
        candidate_errors = sum(
            pair[1]["prediction"]["decision"] != pair[1]["case"]["reference"][pathway]["status"]
            for pair in jointly_decided
        )
        event_recall_pairs: list[tuple[float, float]] = []
        for oracle_row, candidate_row in jointly_decided:
            oracle_reference = oracle_row["case"]["reference"]["oracle_stem"]
            target_intervals = oracle_reference["intervals_samples"]
            if oracle_reference["status"] != "present" or not target_intervals:
                continue
            oracle_matched = maximum_matching_iou(
                target_intervals,
                oracle_row["prediction"]["intervals_samples"],
                iou_threshold,
            )
            candidate_matched = maximum_matching_iou(
                target_intervals,
                candidate_row["prediction"]["intervals_samples"],
                iou_threshold,
            )
            denominator = len(target_intervals)
            event_recall_pairs.append((
                len(oracle_matched) / denominator,
                len(candidate_matched) / denominator,
            ))
        n_joint = len(jointly_decided)
        n_event_pairs = len(event_recall_pairs)
        oracle_event_recall = (
            sum(pair[0] for pair in event_recall_pairs) / n_event_pairs
            if n_event_pairs else None
        )
        candidate_event_recall = (
            sum(pair[1] for pair in event_recall_pairs)
            / n_event_pairs if n_event_pairs else None
        )
        transfer[pathway] = {
            "matched_known_cases": len(matched_known),
            "jointly_decided_cases": n_joint,
            "joint_decision_coverage": n_joint / len(matched_known) if matched_known else None,
            "oracle_errors_on_jointly_decided": oracle_errors,
            "candidate_errors_on_jointly_decided": candidate_errors,
            "paired_selective_risk_delta_vs_oracle": (
                candidate_errors / n_joint - oracle_errors / n_joint
            ) if n_joint else None,
            "interpretation": "positive means worse than oracle on the same jointly decided cases; None means not estimable",
        }
        if has_output_sets:
            transfer[pathway].update({
                "event_transfer_cases": n_event_pairs,
                "oracle_event_recall_on_oracle_truth": oracle_event_recall,
                "candidate_event_recall_on_oracle_truth": candidate_event_recall,
                "paired_event_recall_delta_vs_oracle": (
                    candidate_event_recall - oracle_event_recall
                ) if n_event_pairs and oracle_event_recall is not None
                    and candidate_event_recall is not None else None,
                "event_transfer_interpretation": (
                    "Negative event-recall delta means target events were lost relative "
                    "to the oracle source; this is a paired diagnostic, not a population estimate."
                ),
            })
    sisdr_by_case: dict[str, float | None] = {}
    sisdr_values: list[float] = []
    for case in manifest["cases"]:
        reference = read_pcm16_mono(
            artifact_root / case["artifacts"]["oracle_stem"]["path"], manifest
        )
        estimate = read_pcm16_mono(
            artifact_root / case["artifacts"]["estimated_stem"]["path"], manifest
        )
        value = si_sdr_db(reference, estimate)
        sisdr_by_case[case["case_id"]] = value
        if value is not None:
            sisdr_values.append(value)

    estimate_kinds = sorted({
        case["artifacts"]["estimated_stem"]["provenance_kind"]
        for case in manifest["cases"]
    })
    source_group_counts = Counter(
        case.get("source_group_id", case["case_id"])
        for case in manifest["cases"]
    )
    target_role_counts = Counter(
        case.get("query", {}).get("target_role")
        for case in manifest["cases"]
        if case.get("query", {}).get("target_role") is not None
    )
    cohort_characteristics = {
        "case_count": len(manifest["cases"]),
        "unique_source_group_count": len(source_group_counts),
        "maximum_cases_per_source_group": max(source_group_counts.values()),
        "source_group_case_counts": dict(sorted(source_group_counts.items())),
        "target_role_case_counts": dict(sorted(target_role_counts.items())),
        "independent_unit": "source_group_id",
        "claim_boundary": (
            "Cases that share source_group_id are clustered observations. Target queries, "
            "stems, windows and repeated events from one mixture are not independent recordings."
        ),
    }
    if estimate_kinds == ["synthetic_failure_injection_proxy"]:
        claim_boundary = (
            "Synthetic benchmark execution only. The estimated-stem path consists of controlled "
            "failure-injection proxies, not neural separator outputs. A passing score does not "
            "establish real-audio generalization, source authenticity, human perceptual quality, "
            "or superiority over an external system."
        )
    else:
        claim_boundary = (
            "The manifest includes externally produced separator audio or synthetic proxies. "
            "Digest and declared lineage consistency are checked, but producer declarations do "
            "not prove that a model actually executed or authenticate its checkpoint. A passing "
            "score does not establish real-audio generalization, human perceptual quality, or "
            "superiority over an external system."
        )
    report = {
        "schema_version": "mel-hear-025-score-report-v0.1",
        "manifest_sha256": manifest["manifest_sha256"],
        "system_id": run["system_id"],
        "iou_threshold": iou_threshold,
        "estimated_stem_provenance_kinds": estimate_kinds,
        "separator_signal_metrics": {
            "estimated_stem_si_sdr_db_by_case": sisdr_by_case,
            "mean_si_sdr_db_over_non_silent_targets": (
                sum(sisdr_values) / len(sisdr_values) if sisdr_values else None
            ),
            "valid_si_sdr_cases": len(sisdr_values),
            "warning": "SI-SDR is a waveform reconstruction metric; it does not establish source identity or musical-claim correctness.",
        },
        "by_pathway": metrics,
        "transfer_penalty_vs_oracle": transfer,
        "claim_boundary": claim_boundary,
    }
    if has_output_sets:
        report["cohort_characteristics"] = cohort_characteristics
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    run = json.loads(args.predictions.read_text())
    result = score_predictions(manifest, run, args.artifact_root)
    payload = json.dumps(result, sort_keys=True, indent=2) + "\n"
    if args.out:
        args.out.write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
