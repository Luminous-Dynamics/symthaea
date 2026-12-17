#!/usr/bin/env python3
"""Synthetic graph-scale benchmark for PDOM change-impact closure."""
from __future__ import annotations
import json
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "change_impact"))
from pdom_change_impact_v0_1 import analyze_change_impact


def graph(n: int):
    evidence = [{"evidence_id": "e0", "impact_domains": ["source"], "depends_on": []}]
    evidence.extend(
        {"evidence_id": f"e{i}", "impact_domains": ["other"], "depends_on": [f"e{i-1}"]}
        for i in range(1, n)
    )
    model = {
        "schema_version": "0.1",
        "model_id": f"SYNTHETIC-SCALE-{n}",
        "scope_registry": {"source.path": ["source"], "other.path": ["other"]},
        "evidence": evidence,
        "claims": [{"claim_id": "last", "requires_evidence": [f"e{n-1}"], "sensitive_domains": ["source"]}],
    }
    change = {"change_id": "SCALE-CHANGE", "changed_paths": ["source.path"]}
    return json.dumps(model, sort_keys=True).encode(), json.dumps(change, sort_keys=True).encode()


def measure(n: int, repeats: int):
    model, change = graph(n)
    analyze_change_impact(model, change)  # warm-up excluded
    samples = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter_ns()
        result = analyze_change_impact(model, change)
        samples.append((time.perf_counter_ns() - start) / 1e6)
    ordered = sorted(samples)
    assert result is not None
    return {
        "nodes": n,
        "repeats": repeats,
        "median_ms": round(statistics.median(samples), 3),
        "p95_ms_nearest_rank": round(ordered[min(len(ordered)-1, int(.95*len(ordered)))], 3),
        "invalidated_evidence": len(result["invalidated_evidence"]),
        "disposition": result["disposition"],
    }


def main() -> int:
    results = [measure(n, 7 if n >= 50000 else 9) for n in (1000, 5000, 10000, 50000)]
    print(json.dumps({
        "benchmark_id": "PDOM-CHANGE-IMPACT-SCALE-001",
        "claim_ceiling": "Synthetic Python graph scaling only; not production capacity, reliability or SOTA comparison",
        "environment": {"python": sys.version, "platform": platform.platform(), "machine": platform.machine()},
        "results": results,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
