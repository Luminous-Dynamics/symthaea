#!/usr/bin/env python3
"""Validate a versioned skill artifact's schema and trust/lifecycle invariants."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from skill_lifecycle import validate_skill_lifecycle
from validate import validate_instance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill-artifact", required=True, type=Path)
    args = parser.parse_args(argv)

    try:
        skill = json.loads(args.skill_artifact.read_text(encoding="utf-8"))
        errors = validate_instance("skill", skill)
        if not errors:
            errors = validate_skill_lifecycle(skill)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"discovery-skill-contract: ERROR: {exc}", file=sys.stderr)
        return 2

    if errors:
        print(f"discovery-skill-contract: FAIL ({len(errors)} violation(s))")
        for error in errors:
            print(f"- {error}")
        return 1

    print("discovery-skill-contract: PASS (schema and trust/lifecycle declarations)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
