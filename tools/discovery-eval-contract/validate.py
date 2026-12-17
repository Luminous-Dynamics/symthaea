#!/usr/bin/env python3
"""Validate a discovery episode manifest or one-run receipt against v1 schemas.

This checks JSON Schema structure only. It does not prove source authenticity,
authority, independent verification, scientific correctness, or cross-artifact
consistency; those are separate benchmark gates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker


ROOT = Path(__file__).resolve().parents[2]
SCHEMA_DIR = ROOT / "docs" / "research" / "schemas"
SCHEMA_PATHS = {
    "episode": SCHEMA_DIR / "discovery-episode-manifest-v1.schema.json",
    "receipt": SCHEMA_DIR / "discovery-run-receipt-v1.schema.json",
    "skill": SCHEMA_DIR / "verified-skill-artifact-v1.schema.json",
}


def load_validator(kind: str) -> Draft202012Validator:
    """Load and meta-validate one pinned Draft 2020-12 contract."""
    try:
        schema_path = SCHEMA_PATHS[kind]
    except KeyError as exc:
        raise ValueError(f"unsupported contract kind: {kind}") from exc

    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot load schema {schema_path}: {exc}") from exc

    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=FormatChecker())


def validate_instance(kind: str, instance: Any) -> list[str]:
    """Return deterministic validation errors (empty means structurally valid)."""
    validator = load_validator(kind)
    errors = sorted(
        validator.iter_errors(instance),
        key=lambda error: (
            tuple(str(part) for part in error.absolute_path),
            tuple(str(part) for part in error.absolute_schema_path),
            error.message,
        ),
    )
    return [
        f"/{'/'.join(str(part) for part in error.absolute_path)}: {error.message}"
        for error in errors
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", required=True, choices=sorted(SCHEMA_PATHS))
    parser.add_argument("--instance", required=True, type=Path)
    args = parser.parse_args(argv)

    try:
        instance = json.loads(args.instance.read_text(encoding="utf-8"))
        errors = validate_instance(args.kind, instance)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"discovery-eval-contract: ERROR: {exc}", file=sys.stderr)
        return 2

    if errors:
        print(f"discovery-eval-contract: FAIL ({len(errors)} schema violation(s))")
        for error in errors:
            print(f"- {error}")
        return 1

    print(f"discovery-eval-contract: PASS ({args.kind} schema structure)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
