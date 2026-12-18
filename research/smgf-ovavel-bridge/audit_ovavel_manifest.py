#!/usr/bin/env python3
"""Audit OV-AVEBench's published metadata/annotation manifest without media.

This verifies source identity, metadata-to-annotation joins, splits, class
visibility, and ten-segment masks. It does not read audio/video or evaluate a
model. All-zero masks mean no annotated joint audio-visual foreground, not an
empty scene or proof that neither modality contains activity.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DATASET_ID = "OV-AVEBench"
SOURCE_REPOSITORY = "https://github.com/jasongief/OV-AVEL"
PINNED_META_GIT_BLOB_SHA1 = "2c95b9487190043a221a22b40da05619cda26a7c"
PINNED_ANNOTATION_GIT_BLOB_SHA1 = "ee32fec3cb056444c738143da02e84f23c02ecee"
REQUIRED_COLUMNS = ("split", "cls_name", "cls_type", "vid_name")
VALID_SPLITS = {"train", "val", "test"}
VALID_CLASS_TYPES = {"close", "open"}
SEGMENT_COUNT = 10


def git_blob_sha1(content: bytes) -> str:
    header = b"blob " + str(len(content)).encode("ascii") + b"\0"
    return hashlib.sha1(header + content).hexdigest()


def _fail(message: str) -> None:
    raise ValueError(message)


def parse_metadata(meta_bytes: bytes) -> list[dict[str, str]]:
    try:
        text = meta_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("metadata CSV is not UTF-8") from exc
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if tuple(reader.fieldnames or ()) != REQUIRED_COLUMNS:
        _fail(f"metadata columns must be exactly {REQUIRED_COLUMNS!r}")
    rows: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for line_number, row in enumerate(reader, 2):
        if None in row or any(not isinstance(row.get(key), str) or not row[key].strip() for key in REQUIRED_COLUMNS):
            _fail(f"metadata line {line_number}: all required fields must be non-empty")
        row = {key: row[key].strip() for key in REQUIRED_COLUMNS}
        if row["split"] not in VALID_SPLITS:
            _fail(f"metadata line {line_number}: invalid split {row['split']!r}")
        if row["cls_type"] not in VALID_CLASS_TYPES:
            _fail(f"metadata line {line_number}: invalid cls_type {row['cls_type']!r}")
        if row["vid_name"] in seen_ids:
            _fail(f"metadata line {line_number}: duplicate video ID {row['vid_name']!r}")
        seen_ids.add(row["vid_name"])
        rows.append(row)
    if not rows:
        _fail("metadata CSV contains no records")
    return rows


def parse_mask(raw: Any, video_id: str) -> list[int]:
    if not isinstance(raw, str):
        _fail(f"annotation {video_id}: label must be a JSON-encoded array string")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"annotation {video_id}: label is not valid JSON array text") from exc
    if not isinstance(value, list) or len(value) != SEGMENT_COUNT:
        _fail(f"annotation {video_id}: label must contain exactly {SEGMENT_COUNT} segments")
    if any(type(item) is not int or item not in (0, 1) for item in value):
        _fail(f"annotation {video_id}: each segment label must be integer 0 or 1")
    return value


def audit_manifest(meta_bytes: bytes, annotation_bytes: bytes, *, enforce_snapshot: bool = True) -> dict[str, Any]:
    meta_sha = git_blob_sha1(meta_bytes)
    annotation_sha = git_blob_sha1(annotation_bytes)
    if enforce_snapshot:
        if meta_sha != PINNED_META_GIT_BLOB_SHA1:
            _fail(
                "metadata Git blob SHA does not match the pinned OV-AVEL snapshot; "
                "inspect the change and deliberately update the pin"
            )
        if annotation_sha != PINNED_ANNOTATION_GIT_BLOB_SHA1:
            _fail(
                "annotation Git blob SHA does not match the pinned OV-AVEL snapshot; "
                "inspect the change and deliberately update the pin"
            )

    rows = parse_metadata(meta_bytes)
    try:
        annotations = json.loads(annotation_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("annotation file must be a UTF-8 JSON object") from exc
    if not isinstance(annotations, dict) or not annotations:
        _fail("annotation root must be a non-empty object keyed by video ID")

    metadata_by_id = {row["vid_name"]: row for row in rows}
    metadata_ids = set(metadata_by_id)
    annotation_ids = set(annotations)
    missing = sorted(metadata_ids - annotation_ids)
    extra = sorted(annotation_ids - metadata_ids)
    if missing or extra:
        _fail(f"metadata/annotation IDs must match exactly; missing={len(missing)}, extra={len(extra)}")

    class_type_by_name: dict[str, str] = {}
    class_splits: dict[str, set[str]] = defaultdict(set)
    split_classes: dict[str, set[str]] = defaultdict(set)
    split_type_counts: dict[str, Counter[str]] = defaultdict(Counter)
    split_rows: Counter[str] = Counter()
    split_positive_clips: Counter[str] = Counter()
    split_zero_masks: Counter[str] = Counter()
    split_positive_segments: Counter[str] = Counter()
    class_rows: Counter[str] = Counter()
    class_positive_segments: Counter[str] = Counter()
    total_positive_segments = 0
    total_zero_masks = 0

    for row in rows:
        video_id = row["vid_name"]
        item = annotations[video_id]
        if not isinstance(item, dict) or set(item) != {"category", "label"}:
            _fail(f"annotation {video_id}: expected exactly category and label fields")
        if item["category"] != row["cls_name"]:
            _fail(f"annotation {video_id}: category does not match metadata class")
        category = row["cls_name"]
        class_type = row["cls_type"]
        existing_type = class_type_by_name.setdefault(category, class_type)
        if existing_type != class_type:
            _fail(f"category {category!r} is inconsistently marked close/open")
        mask = parse_mask(item["label"], video_id)
        positives = sum(mask)
        split = row["split"]
        split_rows[split] += 1
        split_classes[split].add(category)
        split_type_counts[split][class_type] += 1
        class_splits[category].add(split)
        class_rows[category] += 1
        split_positive_segments[split] += positives
        class_positive_segments[category] += positives
        total_positive_segments += positives
        if positives:
            split_positive_clips[split] += 1
        else:
            split_zero_masks[split] += 1
            total_zero_masks += 1

    train_classes = split_classes["train"]
    open_classes = {name for name, kind in class_type_by_name.items() if kind == "open"}
    close_classes = {name for name, kind in class_type_by_name.items() if kind == "close"}
    if any(row["cls_type"] == "open" for row in rows if row["split"] == "train"):
        _fail("open-vocabulary classes must not occur in the training split")
    if not close_classes.issubset(train_classes):
        _fail("every close/seen class must occur in the training split")
    if open_classes & train_classes:
        _fail("unseen classes overlap the training class set")

    split_summary = {}
    for split in ("train", "val", "test"):
        split_summary[split] = {
            "videos": split_rows[split],
            "classes": len(split_classes[split]),
            "close_seen_videos": split_type_counts[split]["close"],
            "open_unseen_videos": split_type_counts[split]["open"],
            "videos_with_any_annotated_joint_foreground": split_positive_clips[split],
            "videos_with_all_zero_joint_foreground_mask": split_zero_masks[split],
            "positive_segments_of_10_per_video": split_positive_segments[split],
        }

    class_distribution = {
        "close_seen": sum(1 for kind in class_type_by_name.values() if kind == "close"),
        "open_unseen": sum(1 for kind in class_type_by_name.values() if kind == "open"),
    }
    return {
        "schema_version": 1,
        "dataset_id": DATASET_ID,
        "source_repository": SOURCE_REPOSITORY,
        "source_git_blob_sha1": {
            "metadata_csv": meta_sha,
            "annotation_json": annotation_sha,
        },
        "manifest": {
            "metadata_records": len(rows),
            "annotation_records": len(annotations),
            "unique_video_ids": len(metadata_ids),
            "class_count": len(class_type_by_name),
            "classes_by_type": class_distribution,
            "segments_per_video": SEGMENT_COUNT,
            "positive_joint_foreground_segments": total_positive_segments,
            "videos_with_all_zero_joint_foreground_mask": total_zero_masks,
            "split_summary": split_summary,
        },
        "checks": {
            "metadata_annotation_id_sets_equal": True,
            "video_ids_unique": True,
            "metadata_annotation_categories_match": True,
            "all_masks_have_exactly_10_binary_labels": True,
            "seen_unseen_class_partition_valid": True,
            "open_classes_absent_from_train": True,
            "close_classes_present_in_train": True,
        },
        "interpretation_limits": [
            "An all-zero 10-segment mask means no segment is annotated as joint audio-visual foreground; it does not prove the scene is empty or that either modality has no activity.",
            "One target category per video is not exhaustive multi-label annotation; other candidate categories must not be treated as proven absent events.",
            "The manifest has no sensor acquisition lineage, clock uncertainty, calibration state, independent evidence roots, or causal ground truth.",
            "This audit checks dataset integrity only; it does not run a model or measure SMGF performance.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True, help="ovave_dataset_meta.csv")
    parser.add_argument("--annotations", type=Path, required=True, help="released_ovavel_dataset_anno.json")
    parser.add_argument("--out", type=Path, help="optional JSON audit report")
    parser.add_argument(
        "--allow-unpinned-snapshot", action="store_true",
        help="audit other bytes without enforcing the two reviewed upstream Git blob SHA-1 pins",
    )
    args = parser.parse_args()
    result = audit_manifest(
        args.metadata.read_bytes(), args.annotations.read_bytes(),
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
