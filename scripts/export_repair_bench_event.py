#!/usr/bin/env python3
"""Export one candidate-visible REPAIR-Bench event without evaluator labels.

The checked-in synthetic fixture is public and its expected labels are not
secret. This exporter creates a minimal task envelope for interface testing;
it is not a security boundary or a blind-evaluation service.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from score_repair_bench import candidate_event_view, load_fixture


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-id", required=True)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    try:
        document = load_fixture(args.fixture) if args.fixture else load_fixture()
        event = next(
            (item for item in document["events"] if item.get("event_id") == args.event_id),
            None,
        )
        if event is None:
            raise ValueError(f"event {args.event_id!r} is absent from fixture")
        rendered = json.dumps(
            candidate_event_view(event, document["baseline"]), indent=2, sort_keys=True, ensure_ascii=False
        ) + "\n"
        if args.output:
            args.output.write_text(rendered, encoding="utf-8")
        else:
            print(rendered, end="")
    except (OSError, ValueError, KeyError) as error:
        print(f"REPAIR-Bench candidate export failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
