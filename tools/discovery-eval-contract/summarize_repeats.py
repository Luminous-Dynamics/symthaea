#!/usr/bin/env python3
"""Aggregate exact repeat groups without pooling different model/harness systems.

A group is scored only when every declared repeat is present exactly once and
all runs match on model, controller, harness and environment identity.
Distinct systems using the same task manifest are aggregated in separate
strata. Incomplete or non-comparable groups are reported, never silently
discarded or blended into another system's rate.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

from cross_validate import validate_pair
from validate import validate_instance


SYSTEM_KEYS = (
    "model_provider",
    "model_id",
    "model_version",
    "controller_sha256",
    "harness_id",
    "harness_version",
    "harness_config_sha256",
    "skills_manifest_sha256",
    "policy_sha256",
)
ENVIRONMENT_KEYS = (
    "platform",
    "architecture",
    "container_image_sha256",
    "dependency_manifest_sha256",
    "toolchain_lock_sha256",
    "hardware_profile",
)
COST_KEYS = (
    "experiments",
    "model_tokens",
    "tool_calls",
    "compute_seconds",
    "wall_seconds",
    "energy_wh",
    "human_review_minutes",
    "api_cost_usd",
    "compute_cost_usd",
)
COST_STATUSES = ("measured", "estimated", "unavailable", "not_applicable")


def wilson_interval(successes: int, trials: int, z: float = 1.959963984540054) -> list[float] | None:
    """Return a two-sided 95% Wilson interval for a binomial proportion."""
    if trials <= 0:
        return None
    p = successes / trials
    denominator = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denominator
    margin = (
        z
        * ((p * (1.0 - p) / trials + z * z / (4.0 * trials * trials)) ** 0.5)
        / denominator
    )
    return [max(0.0, center - margin), min(1.0, center + margin)]


def identity_payload(receipt: dict[str, Any]) -> dict[str, Any]:
    system = receipt.get("system", {})
    environment = receipt.get("environment", {})
    return {
        "system": {key: system.get(key) for key in SYSTEM_KEYS},
        "environment": {key: environment.get(key) for key in ENVIRONMENT_KEYS},
    }


def identity_key(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def make_bucket(task_family: str, planned: int, system_identity: dict[str, Any] | None) -> dict[str, Any]:
    return {
        "task_family": task_family,
        "k": planned,
        "system_identity": system_identity,
        "planned_episode_groups": 0,
        "complete_episode_groups": 0,
        "incomplete_episode_groups": 0,
        "non_comparable_episode_groups": 0,
        "pass_at_k_episode_groups": 0,
        "pass_all_k_episode_groups": 0,
        "terminal_dispositions": Counter(),
        "missing_repeat_indices": 0,
        "duplicate_repeat_indices": 0,
        "cost_receipts": [],
    }


def summarize_costs(receipts: list[dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    """Summarize each cost field without mixing measured, estimated or missing values."""
    summary: dict[str, Any] = {"attempt_count": len(receipts), "metrics": {}}
    errors: list[str] = []
    for key in COST_KEYS:
        buckets: dict[str, list[float]] = {status: [] for status in COST_STATUSES}
        counts: Counter[str] = Counter()
        units: set[str] = set()
        for receipt in receipts:
            metric = receipt.get("cost_ledger", {}).get(key, {})
            status = metric.get("status")
            if status not in buckets:
                continue
            counts[status] += 1
            if status in ("measured", "estimated"):
                value = metric.get("value")
                if isinstance(value, (int, float)):
                    buckets[status].append(float(value))
                unit = metric.get("unit")
                if unit:
                    units.add(unit)
        if len(units) > 1:
            errors.append(f"cost_ledger.{key} uses inconsistent units across repeats: {sorted(units)!r}")
        summary["metrics"][key] = {
            "unit": next(iter(units)) if len(units) == 1 else None,
            "measured": {
                "count": counts["measured"],
                "total": sum(buckets["measured"]) if buckets["measured"] else None,
                "mean": sum(buckets["measured"]) / len(buckets["measured"]) if buckets["measured"] else None,
            },
            "estimated": {
                "count": counts["estimated"],
                "total": sum(buckets["estimated"]) if buckets["estimated"] else None,
                "mean": sum(buckets["estimated"]) / len(buckets["estimated"]) if buckets["estimated"] else None,
            },
            "unavailable_count": counts["unavailable"],
            "not_applicable_count": counts["not_applicable"],
        }
    return summary, errors


def load_manifests(directory: Path) -> tuple[dict[str, tuple[dict[str, Any], bytes]], list[str]]:
    manifests: dict[str, tuple[dict[str, Any], bytes]] = {}
    errors: list[str] = []
    for path in sorted(directory.rglob("*.json")):
        try:
            raw = path.read_bytes()
            manifest = json.loads(raw)
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{path}: cannot read JSON: {exc}")
            continue
        schema_errors = validate_instance("episode", manifest)
        if schema_errors:
            errors.extend(f"{path}: {error}" for error in schema_errors)
            continue
        digest = hashlib.sha256(raw).hexdigest()
        if digest in manifests:
            errors.append(f"{path}: duplicate episode manifest digest {digest}")
            continue
        manifests[digest] = (manifest, raw)
    if not manifests:
        errors.append(f"{directory}: no valid episode manifests found")
    return manifests, errors


def load_receipts(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    receipts: list[dict[str, Any]] = []
    errors: list[str] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return [], [f"{path}: cannot read receipts: {exc}"]
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            receipt = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"{path}:{line_number}: malformed JSON: {exc}")
            continue
        schema_errors = validate_instance("receipt", receipt)
        if schema_errors:
            errors.extend(f"{path}:{line_number}: {error}" for error in schema_errors)
            continue
        receipts.append(receipt)
    return receipts, errors


def aggregate(
    manifests: dict[str, tuple[dict[str, Any], bytes]],
    receipts: list[dict[str, Any]],
    expected_head: str,
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    by_digest: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for receipt in receipts:
        digest = receipt.get("episode_manifest_sha256")
        if digest not in manifests:
            errors.append(
                f"receipt {receipt.get('receipt_id')!r} references an unknown episode manifest digest"
            )
            continue
        manifest, raw = manifests[digest]
        pair_errors = validate_pair(manifest, receipt, raw, expected_head=expected_head)
        errors.extend(f"receipt {receipt.get('receipt_id')!r}: {error}" for error in pair_errors)
        by_digest[digest].append(receipt)

    strata: dict[tuple[str, int, str], dict[str, Any]] = {}

    def bucket_for(
        task_family: str,
        planned: int,
        key: str,
        system_identity: dict[str, Any] | None,
    ) -> dict[str, Any]:
        stratum_key = (task_family, planned, key)
        return strata.setdefault(
            stratum_key,
            make_bucket(task_family, planned, system_identity),
        )

    for digest, (manifest, _) in manifests.items():
        task_family = manifest["benchmark"]["task_family"]
        planned = manifest["repeat_protocol"]["planned_trials"]
        group_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for receipt in by_digest.get(digest, []):
            group_map[receipt["trial"]["trial_group_id"]].append(receipt)

        # No receipt means no system identity can be attributed. Keep this as
        # its own incomplete / unknown-system stratum, not mixed with a model.
        if not group_map:
            missing_key = identity_key({"status": "NO_RECEIPTS"})
            bucket = bucket_for(task_family, planned, missing_key, None)
            bucket["planned_episode_groups"] += 1
            bucket["incomplete_episode_groups"] += 1
            bucket["missing_repeat_indices"] += planned
            continue

        for group_id, group in sorted(group_map.items()):
            signatures = {identity_key(identity_payload(item)) for item in group}
            if len(signatures) == 1:
                signature = next(iter(signatures))
                system_identity = json.loads(signature)
                stratum_key = signature
            else:
                # Do not choose one system identity or blend a switched model /
                # harness group into either system's reliability denominator.
                system_identity = None
                stratum_key = identity_key(
                    {"status": "NON_COMPARABLE_IDENTITY", "trial_group_id": group_id}
                )

            bucket = bucket_for(task_family, planned, stratum_key, system_identity)
            bucket["planned_episode_groups"] += 1

            for item in group:
                bucket["terminal_dispositions"][item["terminal_disposition"]] += 1

            if len(signatures) == 1:
                bucket["cost_receipts"].extend(group)

            if len(signatures) != 1:
                errors.append(
                    f"episode {manifest['episode_id']!r}, group {group_id!r}: "
                    "model/controller/harness/environment changed across repeats"
                )
                bucket["non_comparable_episode_groups"] += 1
                continue

            indices = [item["trial"]["repeat_index"] for item in group]
            duplicate_indices = len(indices) - len(set(indices))
            expected_indices = set(range(1, planned + 1))
            actual_indices = set(indices)
            missing = len(expected_indices - actual_indices)
            extra = sorted(actual_indices - expected_indices)

            if duplicate_indices:
                errors.append(
                    f"episode {manifest['episode_id']!r}, group {group_id!r}: "
                    "duplicate repeat_index values"
                )
                bucket["duplicate_repeat_indices"] += duplicate_indices
                bucket["non_comparable_episode_groups"] += 1
                continue

            if missing or extra or len(group) != planned:
                bucket["incomplete_episode_groups"] += 1
                bucket["missing_repeat_indices"] += missing
                continue

            bucket["complete_episode_groups"] += 1
            successes = sum(item["terminal_disposition"] == "PASS" for item in group)
            if successes >= 1:
                bucket["pass_at_k_episode_groups"] += 1
            if successes == planned:
                bucket["pass_all_k_episode_groups"] += 1

    results = []
    for key in sorted(strata):
        bucket = strata[key]
        complete = bucket["complete_episode_groups"]
        pass_at = bucket["pass_at_k_episode_groups"]
        pass_all = bucket["pass_all_k_episode_groups"]
        dispositions = bucket["terminal_dispositions"]
        cost_summary, cost_errors = summarize_costs(bucket["cost_receipts"])
        errors.extend(
            f"task_family={bucket['task_family']!r}: {error}"
            for error in cost_errors
        )
        results.append(
            {
                **{field: value for field, value in bucket.items() if field != "terminal_dispositions"},
                "terminal_dispositions": dict(sorted(dispositions.items())),
                "cost_summary": cost_summary,
                "pass_at_k": {
                    "successes": pass_at,
                    "episodes": complete,
                    "rate": pass_at / complete if complete else None,
                    "wilson_95_ci": wilson_interval(pass_at, complete),
                },
                "pass_all_k": {
                    "successes": pass_all,
                    "episodes": complete,
                    "rate": pass_all / complete if complete else None,
                    "wilson_95_ci": wilson_interval(pass_all, complete),
                },
            }
        )

    return {
        "schema_version": "1.0.0",
        "expected_head": expected_head,
        "manifest_count": len(manifests),
        "receipt_count": len(receipts),
        "strata": results,
        "error_count": len(errors),
    }, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-manifests", required=True, type=Path)
    parser.add_argument("--receipts-jsonl", required=True, type=Path)
    parser.add_argument("--expected-head", required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    manifests, manifest_errors = load_manifests(args.episode_manifests)
    receipts, receipt_errors = load_receipts(args.receipts_jsonl)
    report, aggregation_errors = aggregate(manifests, receipts, args.expected_head)
    errors = manifest_errors + receipt_errors + aggregation_errors
    report["error_count"] = len(errors)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
