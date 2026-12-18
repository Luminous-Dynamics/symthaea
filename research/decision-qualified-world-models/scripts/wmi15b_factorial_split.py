#!/usr/bin/env python3
"""Deterministic compositional split fixture for WMI-15B.

Four binary mechanism factors yield 16 full compositions. Training uses even
parity and test uses odd parity. Every factor value and every pairwise factor
combination occurs in training, while every test 4-way composition is unseen.
This is a split-integrity fixture, not a learned-model experiment.
"""
from __future__ import annotations
import argparse
import itertools
import json
from pathlib import Path
from typing import Any

FACTORS = {
    "actuator": ("direct", "inverted"),
    "terrain": ("open", "friction"),
    "sensor": ("full", "aliased"),
    "objective": ("reach", "avoid"),
}


def compositions() -> list[dict[str, str]]:
    names = tuple(FACTORS)
    return [
        {name: FACTORS[name][bit] for name, bit in zip(names, bits)}
        for bits in itertools.product((0, 1), repeat=len(names))
    ]


def signature(row: dict[str, str]) -> tuple[str, ...]:
    return tuple(row[name] for name in FACTORS)


def parity(row: dict[str, str]) -> int:
    return sum(FACTORS[name].index(row[name]) for name in FACTORS) % 2


def build_manifest() -> dict[str, Any]:
    rows = compositions()
    train = [r for r in rows if parity(r) == 0]
    test = [r for r in rows if parity(r) == 1]
    train_sigs = {signature(r) for r in train}
    test_sigs = {signature(r) for r in test}
    factor_coverage = {
        name: sorted({r[name] for r in train}) == sorted(FACTORS[name])
        for name in FACTORS
    }
    pair_coverage = {}
    names = tuple(FACTORS)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            observed = {(r[left], r[right]) for r in train}
            expected = set(itertools.product(FACTORS[left], FACTORS[right]))
            pair_coverage[f"{left}::{right}"] = observed == expected
    return {
        "schema": "dqwm.wmi15b.factorial_split.v1",
        "split_rule": "even_parity_train_odd_parity_test",
        "factors": {k: list(v) for k, v in FACTORS.items()},
        "composition_count": len(rows),
        "train_count": len(train),
        "test_count": len(test),
        "train": train,
        "test": test,
        "checks": {
            "composition_sets_disjoint": train_sigs.isdisjoint(test_sigs),
            "all_test_compositions_unseen": all(signature(r) not in train_sigs for r in test),
            "every_factor_value_seen_in_train": all(factor_coverage.values()),
            "every_pairwise_combination_seen_in_train": all(pair_coverage.values()),
            "factor_value_coverage": factor_coverage,
            "pairwise_coverage": pair_coverage,
        },
        "claim_boundary": "Deterministic split-integrity fixture only; no model has been trained or evaluated.",
    }


def validate(manifest: dict[str, Any]) -> None:
    checks = manifest["checks"]
    required = (
        "composition_sets_disjoint",
        "all_test_compositions_unseen",
        "every_factor_value_seen_in_train",
        "every_pairwise_combination_seen_in_train",
    )
    failed = [name for name in required if checks.get(name) is not True]
    if failed:
        raise ValueError(f"WMI-15B split integrity failed: {failed}")
    if manifest["composition_count"] != manifest["train_count"] + manifest["test_count"]:
        raise ValueError("composition count does not reconcile")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("wmi15b_factorial_split.json"))
    args = parser.parse_args()
    manifest = build_manifest()
    validate(manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "PASS", "out": str(args.out), "checks": manifest["checks"]}, indent=2))


if __name__ == "__main__":
    main()
