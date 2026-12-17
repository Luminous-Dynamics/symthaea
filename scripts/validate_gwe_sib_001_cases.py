#!/usr/bin/env python3
"""Validate cross-case invariants for the GWE-SIB-001 JSONL corpus.

The companion pilot-case.schema.json validates each record's structure.
This script validates constraints that span multiple rows. It uses only the
Python standard library and does not execute renderers or score model output.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

FAMILY_BY_PREFIX = {
    "I": "identity_revisit",
    "S": "state_persistence",
    "G": "cross_view_geometry",
    "E": "surgical_edit",
    "C": "causal_counterfactual",
    "U": "epistemic_intent",
}
CASE_ID = re.compile(r"^GWE-001-([ISGECU])([0-9]{2})$")


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, raw in enumerate(stream, start=1):
            if not raw.strip():
                raise ValueError(f"line {line_number}: blank JSONL rows are not allowed")
            try:
                value = json.loads(raw)
            except json.JSONDecodeError as error:
                raise ValueError(f"line {line_number}: invalid JSON: {error}") from error
            if not isinstance(value, dict):
                raise ValueError(f"line {line_number}: each row must be a JSON object")
            rows.append(value)
    return rows


def validate_rows(rows: list[dict], profile: str) -> list[str]:
    errors: list[str] = []
    if not rows:
        return ["corpus is empty"]

    ids: list[str] = []
    counts: collections.Counter[str] = collections.Counter()
    negative_ids: list[str] = []

    for index, row in enumerate(rows, start=1):
        case_id = row.get("case_id")
        family = row.get("family")
        if not isinstance(family, str):
            errors.append(f"row {index} ({case_id!r}): family must be a string")
            continue
        match = CASE_ID.fullmatch(case_id) if isinstance(case_id, str) else None
        if match is None:
            errors.append(f"row {index}: invalid case_id {case_id!r}")
            continue

        prefix, ordinal = match.groups()
        expected_family = FAMILY_BY_PREFIX[prefix]
        if family != expected_family:
            errors.append(
                f"row {index} ({case_id}): family {family!r} does not match "
                f"ID family {expected_family!r}"
            )
        if int(ordinal) < 1:
            errors.append(f"row {index} ({case_id}): case ordinal must be positive")

        ids.append(case_id)
        counts[family] += 1

        if not isinstance(row.get("negative_control"), bool):
            errors.append(f"row {index} ({case_id}): negative_control must be boolean")
        elif row["negative_control"]:
            negative_ids.append(case_id)

        for field in ("initial_entities", "actions", "hard_invariants", "epistemic_controls"):
            values = row.get(field)
            if not isinstance(values, list) or not values:
                errors.append(f"row {index} ({case_id}): {field} must be a non-empty array")
            elif any(not isinstance(item, str) or not item.strip() for item in values):
                errors.append(f"row {index} ({case_id}): {field} contains a non-string/empty item")
            elif len(values) != len(set(values)):
                errors.append(f"row {index} ({case_id}): {field} contains duplicate entries")

    duplicates = sorted(
        case_id for case_id, count in collections.Counter(ids).items() if count > 1
    )
    if duplicates:
        errors.append(f"duplicate case IDs: {', '.join(duplicates)}")

    missing_families = sorted(set(FAMILY_BY_PREFIX.values()) - set(counts))
    if missing_families:
        errors.append(f"missing scenario families: {', '.join(missing_families)}")

    if profile == "pilot":
        if len(rows) != 24:
            errors.append(f"pilot profile requires exactly 24 rows; found {len(rows)}")
        for family in FAMILY_BY_PREFIX.values():
            if counts[family] != 4:
                errors.append(f"pilot profile requires four {family} cases; found {counts[family]}")
        expected_ids = {
            f"GWE-001-{prefix}{ordinal:02d}"
            for prefix in FAMILY_BY_PREFIX
            for ordinal in range(1, 5)
        }
        if set(ids) != expected_ids:
            missing = sorted(expected_ids - set(ids))
            unexpected = sorted(set(ids) - expected_ids)
            errors.append(f"pilot case IDs mismatch; missing={missing}, unexpected={unexpected}")
        if negative_ids != ["GWE-001-U04"]:
            errors.append(
                "pilot negative-control set must be exactly ['GWE-001-U04']; "
                f"found {negative_ids!r}"
            )
    elif profile == "expanded":
        if len(rows) < 120:
            errors.append(f"expanded profile requires at least 120 rows; found {len(rows)}")
        for family in FAMILY_BY_PREFIX.values():
            if counts[family] < 20:
                errors.append(
                    f"expanded profile requires at least 20 {family} cases; found {counts[family]}"
                )
    else:
        errors.append(f"unsupported profile: {profile}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=Path("docs/research/gwe-sib-001/pilot_cases.jsonl"),
    )
    parser.add_argument("--profile", choices=("pilot", "expanded"), default="pilot")
    args = parser.parse_args()

    try:
        rows = load_jsonl(args.path)
        errors = validate_rows(rows, args.profile)
    except (OSError, ValueError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1

    counts = collections.Counter(row["family"] for row in rows)
    print(f"PASS: {len(rows)} GWE-SIB-001 rows ({args.profile} profile)")
    for family in sorted(counts):
        print(f"  {family}: {counts[family]}")
    negative = [row["case_id"] for row in rows if row["negative_control"]]
    print("  negative controls:", ", ".join(negative) if negative else "none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
