#!/usr/bin/env python3
"""Evaluate OV-AVEBench predictions with pinned manifests and split-safe metrics.

This evaluates supplied predictions only. It does not download media, run a
model, infer causal dependencies, or treat unannotated classes as negatives.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any

from audit_ovavel_manifest import (
    DATASET_ID,
    PINNED_META_GIT_BLOB_SHA1,
    PINNED_ANNOTATION_GIT_BLOB_SHA1,
    git_blob_sha1,
    parse_mask,
    parse_metadata,
)

PREDICTION_SCHEMA_VERSION = 1
VALID_SPLITS = {"val", "test"}


def _finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{field} must be finite")
    return parsed


def _binary_metrics(tp: int, fp: int, fn: int, tn: int) -> dict[str, Any]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1,
        "specificity": specificity,
    }


def _validate_predictions(
    prediction_data: Any,
    expected_video_ids: set[str],
    expected_vocab: list[str],
    expected_source: dict[str, str],
) -> dict[str, dict[str, Any]]:
    if not isinstance(prediction_data, dict):
        raise ValueError("prediction document must be a JSON object")
    if prediction_data.get("schema_version") != PREDICTION_SCHEMA_VERSION:
        raise ValueError("unsupported prediction schema_version")
    if prediction_data.get("dataset_id") != DATASET_ID:
        raise ValueError(f"dataset_id must be {DATASET_ID}")
    source = prediction_data.get("source_git_blob_sha1")
    if source != expected_source:
        raise ValueError("prediction source_git_blob_sha1 does not match the supplied pinned manifests")

    model = prediction_data.get("model")
    if not isinstance(model, dict):
        raise ValueError("model metadata is required")
    for key in ("name", "version", "checkpoint_sha256"):
        value = model.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"model.{key} must be a non-empty string")
    digest = model["checkpoint_sha256"].strip().lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError("model.checkpoint_sha256 must be a 64-character hexadecimal SHA-256")

    vocab = prediction_data.get("candidate_vocab")
    if not isinstance(vocab, list) or any(not isinstance(x, str) or not x.strip() for x in vocab):
        raise ValueError("candidate_vocab must be an array of non-empty class names")
    if len(vocab) != len(set(vocab)):
        raise ValueError("candidate_vocab contains duplicate class names")
    if set(vocab) != set(expected_vocab):
        raise ValueError("candidate_vocab must exactly equal the full pinned dataset class vocabulary")

    entries = prediction_data.get("predictions")
    if not isinstance(entries, list) or not entries:
        raise ValueError("predictions must be a non-empty array")
    indexed: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(entries):
        if not isinstance(item, dict):
            raise ValueError(f"predictions[{index}] must be an object")
        video_id = item.get("video_id")
        if not isinstance(video_id, str) or not video_id.strip():
            raise ValueError(f"predictions[{index}].video_id must be a non-empty string")
        if video_id in indexed:
            raise ValueError(f"duplicate prediction video_id: {video_id}")
        if video_id not in expected_video_ids:
            raise ValueError(f"prediction contains video outside requested evaluation splits: {video_id}")

        segment_scores = item.get("segment_scores")
        if not isinstance(segment_scores, list) or len(segment_scores) != 10:
            raise ValueError(f"{video_id}: segment_scores must contain exactly 10 values")
        segment_values = [
            _finite_number(value, f"{video_id}.segment_scores[{i}]")
            for i, value in enumerate(segment_scores)
        ]
        if any(value < 0.0 or value > 1.0 for value in segment_values):
            raise ValueError(f"{video_id}: segment scores must be in [0, 1]")

        class_scores = item.get("class_scores")
        if not isinstance(class_scores, dict) or set(class_scores) != set(expected_vocab):
            raise ValueError(f"{video_id}: class_scores must contain exactly the pinned candidate vocabulary")
        normalized_class_scores = {
            label: _finite_number(class_scores[label], f"{video_id}.class_scores[{label!r}]")
            for label in expected_vocab
        }
        indexed[video_id] = {
            "segment_scores": segment_values,
            "class_scores": normalized_class_scores,
        }

    missing = sorted(expected_video_ids - set(indexed))
    extra = sorted(set(indexed) - expected_video_ids)
    if missing or extra:
        raise ValueError(
            f"prediction video IDs must exactly match requested splits; "
            f"missing={len(missing)}, extra={len(extra)}"
        )
    return indexed


def _segment_counts(
    rows: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    threshold: float,
) -> tuple[int, int, int, int, int]:
    tp = fp = fn = tn = exact_masks = 0
    for row in rows:
        video_id = row["vid_name"]
        gold = parse_mask(row["_mask_raw"], video_id)
        scores = predictions[video_id]["segment_scores"]
        predicted = [int(score >= threshold) for score in scores]
        tp += sum(1 for g, p in zip(gold, predicted) if g == 1 and p == 1)
        fp += sum(1 for g, p in zip(gold, predicted) if g == 0 and p == 1)
        fn += sum(1 for g, p in zip(gold, predicted) if g == 1 and p == 0)
        tn += sum(1 for g, p in zip(gold, predicted) if g == 0 and p == 0)
        exact_masks += predicted == gold
    return tp, fp, fn, tn, exact_masks


def _choose_validation_threshold(
    rows: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
) -> tuple[float, dict[str, Any]]:
    """Maximize segment micro-F1 on validation only; ties prefer higher threshold."""
    values = sorted({
        score
        for row in rows
        for score in predictions[row["vid_name"]]["segment_scores"]
    })
    candidates = sorted(set([0.0, 1.000000000001, *values]))
    best: tuple[float, float, dict[str, Any]] | None = None
    for threshold in candidates:
        tp, fp, fn, tn, _ = _segment_counts(rows, predictions, threshold)
        metrics = _binary_metrics(tp, fp, fn, tn)
        key = (metrics["f1"], threshold)
        if best is None or key > (best[0], best[1]):
            best = (metrics["f1"], threshold, metrics)
    assert best is not None
    return best[1], {
        "selection_metric": "validation_segment_micro_f1",
        "validation_segment_metrics_at_selected_threshold": best[2],
        "tie_break": "higher threshold to reduce foreground false positives",
        "candidate_threshold_count": len(candidates),
    }


def _evaluate_split(
    split: str,
    rows: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    tp, fp, fn, tn, exact_masks = _segment_counts(rows, predictions, threshold)
    segment_metrics = _binary_metrics(tp, fp, fn, tn)

    clip_tp = clip_fp = clip_fn = clip_tn = 0
    false_foreground_zero_mask_clips = zero_mask_clips = 0
    class_type_correct: dict[str, list[bool]] = defaultdict(list)
    target_ranks: list[int] = []
    target_margins: list[float] = []
    per_class_correct: Counter[str] = Counter()
    per_class_total: Counter[str] = Counter()

    for row in rows:
        video_id = row["vid_name"]
        gold_mask = parse_mask(row["_mask_raw"], video_id)
        gold_positive = any(gold_mask)
        segment_scores = predictions[video_id]["segment_scores"]
        predicted_positive = any(score >= threshold for score in segment_scores)

        if gold_positive and predicted_positive:
            clip_tp += 1
        elif not gold_positive and predicted_positive:
            clip_fp += 1
        elif gold_positive and not predicted_positive:
            clip_fn += 1
        else:
            clip_tn += 1

        if not gold_positive:
            zero_mask_clips += 1
            if predicted_positive:
                false_foreground_zero_mask_clips += 1
            continue

        label = row["cls_name"]
        scores = predictions[video_id]["class_scores"]
        ranking = sorted(scores, key=lambda cls: (-scores[cls], cls))
        rank = ranking.index(label) + 1
        rival_score = max(score for cls, score in scores.items() if cls != label)
        margin = scores[label] - rival_score
        correct = ranking[0] == label

        target_ranks.append(rank)
        target_margins.append(margin)
        class_type_correct[row["cls_type"]].append(correct)
        per_class_correct[label] += int(correct)
        per_class_total[label] += 1

    clip_metrics = _binary_metrics(clip_tp, clip_fp, clip_fn, clip_tn)
    per_class_accuracy = {
        label: per_class_correct[label] / per_class_total[label]
        for label in sorted(per_class_total)
    }
    macro_accuracy = (
        sum(per_class_accuracy.values()) / len(per_class_accuracy)
        if per_class_accuracy else None
    )

    def _type_summary(values: list[bool]) -> dict[str, Any] | None:
        if not values:
            return None
        return {
            "videos": len(values),
            "top1_accuracy": sum(values) / len(values),
            "correct": sum(values),
        }

    return {
        "split": split,
        "videos": len(rows),
        "segment_foreground": {
            **segment_metrics,
            "exact_10_segment_mask_accuracy": exact_masks / len(rows) if rows else 0.0,
            "threshold": threshold,
        },
        "clip_foreground_presence": clip_metrics,
        "zero_mask_analysis": {
            "videos_with_all_zero_gold_mask": zero_mask_clips,
            "false_foreground_predictions_on_all_zero_masks": false_foreground_zero_mask_clips,
            "false_foreground_rate_on_all_zero_masks": (
                false_foreground_zero_mask_clips / zero_mask_clips if zero_mask_clips else None
            ),
            "interpretation": "all-zero means no annotated joint audio-visual foreground, not an empty scene",
        },
        "class_retrieval": {
            "positive_foreground_videos": len(target_ranks),
            "top1_accuracy": (
                sum(per_class_correct.values()) / sum(per_class_total.values())
                if target_ranks else None
            ),
            "macro_per_class_top1_accuracy": macro_accuracy,
            "top1_accuracy_by_visibility": {
                "close_seen": _type_summary(class_type_correct["close"]),
                "open_unseen": _type_summary(class_type_correct["open"]),
            },
            "mean_target_rank": sum(target_ranks) / len(target_ranks) if target_ranks else None,
            "median_target_rank": median(target_ranks) if target_ranks else None,
            "mean_target_minus_best_rival_score": (
                sum(target_margins) / len(target_margins) if target_margins else None
            ),
            "median_target_minus_best_rival_score": median(target_margins) if target_margins else None,
            "score_semantics": "raw class-score margin; uncalibrated and not a probability",
        },
    }


def evaluate_predictions(
    metadata_bytes: bytes,
    annotation_bytes: bytes,
    prediction_data: Any,
    *,
    splits: list[str] | None = None,
    threshold: float | None = None,
    tune_on_validation: bool = False,
    enforce_snapshot: bool = True,
) -> dict[str, Any]:
    if threshold is not None and tune_on_validation:
        raise ValueError("provide a fixed threshold or tune_on_validation, not both")
    if threshold is not None:
        threshold = _finite_number(threshold, "threshold")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
    if threshold is None and not tune_on_validation:
        raise ValueError("a fixed --threshold or --tune-on-validation is required")

    meta_sha = git_blob_sha1(metadata_bytes)
    annotation_sha = git_blob_sha1(annotation_bytes)
    source = {"metadata_csv": meta_sha, "annotation_json": annotation_sha}
    if enforce_snapshot and source != {
        "metadata_csv": PINNED_META_GIT_BLOB_SHA1,
        "annotation_json": PINNED_ANNOTATION_GIT_BLOB_SHA1,
    }:
        raise ValueError("supplied manifests do not match the pinned OV-AVEL snapshot")
    rows = parse_metadata(metadata_bytes)
    annotations = json.loads(annotation_bytes.decode("utf-8"))
    class_type_by_name: dict[str, str] = {}
    class_vocab = sorted({row["cls_name"] for row in rows})
    for row in rows:
        prior = class_type_by_name.setdefault(row["cls_name"], row["cls_type"])
        if prior != row["cls_type"]:
            raise ValueError(f"class {row['cls_name']!r} has inconsistent close/open type")

    selected_splits = splits or ["val", "test"]
    if not selected_splits or len(selected_splits) != len(set(selected_splits)):
        raise ValueError("splits must be a non-empty list of unique split names")
    if any(split not in VALID_SPLITS for split in selected_splits):
        raise ValueError("only val and test are supported; training data are never scored here")
    if tune_on_validation and "val" not in selected_splits:
        raise ValueError("validation split must be included when tuning threshold")

    selected_rows = []
    for row in rows:
        if row["split"] not in selected_splits:
            continue
        item = annotations.get(row["vid_name"])
        if not isinstance(item, dict) or item.get("category") != row["cls_name"]:
            raise ValueError(f"annotation missing or category mismatch for {row['vid_name']}")
        new_row = dict(row)
        new_row["_mask_raw"] = item.get("label")
        # Validate masks now, even if a split later has no positive examples.
        parse_mask(new_row["_mask_raw"], row["vid_name"])
        selected_rows.append(new_row)

    expected_ids = {row["vid_name"] for row in selected_rows}
    if len(expected_ids) != len(selected_rows):
        raise ValueError("duplicate video IDs in selected metadata")

    predictions = _validate_predictions(prediction_data, expected_ids, class_vocab, source)
    by_split = {
        split: [row for row in selected_rows if row["split"] == split]
        for split in selected_splits
    }
    for split, split_rows in by_split.items():
        if not split_rows:
            raise ValueError(f"requested split {split!r} has no records")

    threshold_selection = None
    if tune_on_validation:
        threshold, threshold_selection = _choose_validation_threshold(by_split["val"], predictions)

    assert threshold is not None
    reports = {
        split: _evaluate_split(split, by_split[split], predictions, threshold)
        for split in selected_splits
    }
    return {
        "schema_version": 1,
        "dataset_id": DATASET_ID,
        "source_git_blob_sha1": source,
        "model": prediction_data["model"],
        "evaluated_splits": selected_splits,
        "threshold": {
            "value": threshold,
            "selection": threshold_selection or {"method": "fixed", "source": "caller-supplied"},
        },
        "results": reports,
        "interpretation_limits": [
            "This evaluates supplied predictions only; it does not establish causal inference or acquisition independence.",
            "An all-zero mask is no annotated joint audio-visual foreground, not proof of an empty scene or absent unimodal activity.",
            "The dataset is not exhaustive multi-label annotation; non-target class labels are not treated as verified negative events.",
            "Class scores and target-rival margins are uncalibrated unless separately calibrated on held-out data.",
            "Only validation/test splits are scored; test labels must remain sealed until model, candidate vocabulary, and threshold are frozen.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True, help="JSON prediction bundle; see README schema")
    parser.add_argument("--splits", nargs="+", choices=sorted(VALID_SPLITS), default=["val", "test"])
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--tune-on-validation", action="store_true")
    parser.add_argument(
        "--allow-unpinned-snapshot", action="store_true",
        help="permit test/alternate manifests that do not match the reviewed upstream Git blob pins",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = evaluate_predictions(
        args.metadata.read_bytes(),
        args.annotations.read_bytes(),
        json.loads(args.predictions.read_text(encoding="utf-8")),
        splits=args.splits,
        threshold=args.threshold,
        tune_on_validation=args.tune_on_validation,
        enforce_snapshot=not args.allow_unpinned_snapshot,
    )
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
