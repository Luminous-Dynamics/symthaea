#!/usr/bin/env python3
"""Validate one episode manifest and one run receipt as a bound pair."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from cross_validate import validate_pair
from validate import validate_instance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-manifest", required=True, type=Path)
    parser.add_argument("--run-receipt", required=True, type=Path)
    parser.add_argument("--expected-head", required=True)
    args = parser.parse_args(argv)

    try:
        episode_bytes = args.episode_manifest.read_bytes()
        episode = json.loads(episode_bytes)
        receipt_bytes = args.run_receipt.read_bytes()
        receipt = json.loads(receipt_bytes)
        errors = []
        errors.extend(
            f"episode: {error}"
            for error in validate_instance("episode", episode)
        )
        errors.extend(
            f"receipt: {error}"
            for error in validate_instance("receipt", receipt)
        )
        if not errors:
            errors.extend(
                validate_pair(
                    episode,
                    receipt,
                    episode_bytes,
                    expected_head=args.expected_head,
                )
            )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"discovery-eval-pair: ERROR: {exc}", file=sys.stderr)
        return 2

    if errors:
        print(f"discovery-eval-pair: FAIL ({len(errors)} invariant violation(s))")
        for error in errors:
            print(f"- {error}")
        return 1

    print("discovery-eval-pair: PASS (schema and cross-artifact invariants)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
