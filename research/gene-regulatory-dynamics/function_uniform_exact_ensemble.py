#!/usr/bin/env python3
"""Exact function-uniform ensemble for a four-node, fixed-topology Boolean network.

Enumerates all 16^4 assignments of 2-input local Boolean functions to a
fixed directed topology. This is an exact toy null ensemble, not a biological
dataset and not a replacement for BoolForge's constrained samplers.
"""
from __future__ import annotations
import csv
import itertools
import json
import math
import statistics
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)
N = 4
STATE_COUNT = 1 << N
FUNCTIONS = tuple(range(16))


def f_eval(function_id: int, x: int, y: int) -> int:
    table_index = (x & 1) | ((y & 1) << 1)
    return (function_id >> table_index) & 1


def is_canalizing(function_id: int) -> bool:
    vals = {(x, y): f_eval(function_id, x, y) for x in (0, 1) for y in (0, 1)}
    for variable in (0, 1):
        for fixed in (0, 1):
            outputs = {
                out for (x, y), out in vals.items()
                if (x if variable == 0 else y) == fixed
            }
            if len(outputs) == 1:
                return True
    return False


def essential_inputs(function_id: int) -> int:
    essential = 0
    for variable in (0, 1):
        for other in (0, 1):
            pair0 = (other, 0) if variable == 1 else (0, other)
            pair1 = (other, 1) if variable == 1 else (1, other)
            if f_eval(function_id, *pair0) != f_eval(function_id, *pair1):
                essential += 1
                break
    return essential


def build_transition(functions: tuple[int, ...]) -> list[int]:
    # Each node receives its two predecessor nodes: (i-1) mod 4, (i-2) mod 4.
    transition = [0] * STATE_COUNT
    for state in range(STATE_COUNT):
        nxt = 0
        for node, fn in enumerate(functions):
            r0 = (node - 1) % N
            r1 = (node - 2) % N
            x = (state >> r0) & 1
            y = (state >> r1) & 1
            if f_eval(fn, x, y):
                nxt |= 1 << node
        transition[state] = nxt
    return transition


def canonical_cycle(cycle: list[int]) -> tuple[int, ...]:
    p = min(range(len(cycle)), key=cycle.__getitem__)
    return tuple(cycle[p:] + cycle[:p])


def attractor_census(transition: list[int]) -> tuple[list[tuple[int, ...]], list[int]]:
    owner: list[int | None] = [None] * STATE_COUNT
    cycles: list[tuple[int, ...]] = []
    basins: list[int] = []
    for start in range(STATE_COUNT):
        if owner[start] is not None:
            basins[owner[start]] += 1
            continue
        path: list[int] = []
        positions: dict[int, int] = {}
        current = start
        while True:
            if owner[current] is not None:
                aid = owner[current]
                for item in path:
                    owner[item] = aid
                basins[aid] += 1
                break
            if current in positions:
                aid = len(cycles)
                cycles.append(canonical_cycle(path[positions[current]:]))
                basins.append(1)
                for item in path:
                    owner[item] = aid
                break
            positions[current] = len(path)
            path.append(current)
            current = transition[current]
    assert sum(basins) == STATE_COUNT
    return cycles, basins


def derrida_value(transition: list[int]) -> float:
    total = 0
    for state in range(STATE_COUNT):
        for bit in range(N):
            total += (transition[state] ^ transition[state ^ (1 << bit)]).bit_count()
    return total / (STATE_COUNT * N)


def entropy(values: list[int]) -> float:
    total = sum(values)
    return -sum((v / total) * math.log2(v / total) for v in values if v)


def metrics(functions: tuple[int, ...]) -> dict[str, float | int | str]:
    transition = build_transition(functions)
    cycles, basins = attractor_census(transition)
    biases = [sum(f_eval(fn, x, y) for x in (0, 1) for y in (0, 1)) / 4 for fn in functions]
    canalizing = [int(is_canalizing(fn)) for fn in functions]
    essentials = [essential_inputs(fn) for fn in functions]
    return {
        "functions": ",".join(map(str, functions)),
        "canalizing_fraction": sum(canalizing) / N,
        "mean_rule_bias": statistics.mean(biases),
        "rule_bias_variance": statistics.pvariance(biases),
        "mean_essential_inputs": statistics.mean(essentials),
        "attractor_count": len(cycles),
        "periodic_attractor_count": sum(len(c) > 1 for c in cycles),
        "mean_cycle_length": statistics.mean([len(c) for c in cycles]),
        "basin_entropy_bits": entropy(basins),
        "derrida_value": derrida_value(transition),
        "largest_basin_fraction": max(basins) / STATE_COUNT,
    }


def standardized(x: np.ndarray) -> np.ndarray:
    sd = x.std(ddof=0)
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def main() -> None:
    rows = [metrics(tuple(fs)) for fs in itertools.product(FUNCTIONS, repeat=N)]
    csv_path = OUT / "exact_function_uniform_4node_ensemble.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    keys = [
        "canalizing_fraction", "mean_rule_bias", "rule_bias_variance",
        "mean_essential_inputs", "attractor_count", "periodic_attractor_count",
        "mean_cycle_length", "basin_entropy_bits", "derrida_value",
        "largest_basin_fraction",
    ]
    mat = {k: np.array([float(r[k]) for r in rows], dtype=float) for k in keys}

    def safe_corr(a: np.ndarray, b: np.ndarray) -> float | None:
        if a.std(ddof=0) == 0 or b.std(ddof=0) == 0:
            return None
        return float(np.corrcoef(a, b)[0, 1])

    corr_map = {k: {j: safe_corr(mat[k], mat[j]) for j in keys} for k in keys}
    feature_keys = [
        "canalizing_fraction", "mean_rule_bias",
        "rule_bias_variance", "mean_essential_inputs",
    ]
    x = np.column_stack([np.ones(len(rows))] + [standardized(mat[k]) for k in feature_keys])
    reduced_keys = ["mean_rule_bias", "rule_bias_variance", "mean_essential_inputs"]
    reduced_x = np.column_stack([np.ones(len(rows))] + [standardized(mat[k]) for k in reduced_keys])
    regressions = {}
    for outcome in [
        "derrida_value", "basin_entropy_bits", "attractor_count",
        "largest_basin_fraction",
    ]:
        y = standardized(mat[outcome])
        beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        residual = y - x @ beta
        ss_res = float((residual ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        reduced_beta, *_ = np.linalg.lstsq(reduced_x, y, rcond=None)
        reduced_resid = y - reduced_x @ reduced_beta
        ss_res_reduced = float((reduced_resid ** 2).sum())
        regressions[outcome] = {
            "standardized_coefficients": {
                "intercept": float(beta[0]),
                **{k: float(beta[i + 1]) for i, k in enumerate(feature_keys)},
            },
            "r_squared": 1 - ss_res / ss_tot if ss_tot else 1.0,
            "incremental_r_squared_from_canalization": (
                (ss_res_reduced - ss_res) / ss_res_reduced if ss_res_reduced else 0.0
            ),
        }

    def exact_matched_differences(control_fields: tuple[str, ...]) -> dict:
        strata: dict[tuple[float, ...], list[tuple[float, float]]] = {}
        for row in rows:
            key = tuple(round(float(row[field]), 8) for field in control_fields)
            strata.setdefault(key, []).append((
                float(row["canalizing_fraction"]), float(row["derrida_value"])
            ))
        differences = []
        for key, items in strata.items():
            fractions = sorted({item[0] for item in items})
            if len(fractions) < 2:
                continue
            low, high = fractions[0], fractions[-1]
            low_values = [value for fraction, value in items if fraction == low]
            high_values = [value for fraction, value in items if fraction == high]
            if low_values and high_values:
                differences.append({
                    "controls": {field: key[i] for i, field in enumerate(control_fields)},
                    "low_canalization_fraction": low,
                    "high_canalization_fraction": high,
                    "low_mean_derrida": statistics.mean(low_values),
                    "high_mean_derrida": statistics.mean(high_values),
                    "high_minus_low_derrida": statistics.mean(high_values) - statistics.mean(low_values),
                    "n_low": len(low_values),
                    "n_high": len(high_values),
                })
        deltas = [entry["high_minus_low_derrida"] for entry in differences]
        return {
            "control_fields": list(control_fields),
            "n_matched_strata": len(differences),
            "mean_high_minus_low_canalization_derrida": (
                float(statistics.mean(deltas)) if deltas else None
            ),
            "negative_strata": sum(delta < 0 for delta in deltas),
            "zero_strata": sum(delta == 0 for delta in deltas),
            "positive_strata": sum(delta > 0 for delta in deltas),
            "strata": differences,
        }

    matched_comparisons = {
        "mean_bias_and_rule_bias_variance": exact_matched_differences(
            ("mean_rule_bias", "rule_bias_variance")
        ),
        "mean_bias_and_effective_degree": exact_matched_differences(
            ("mean_rule_bias", "mean_essential_inputs")
        ),
        "rule_bias_variance_and_effective_degree": exact_matched_differences(
            ("rule_bias_variance", "mean_essential_inputs")
        ),
        "all_three_controls": exact_matched_differences(
            ("mean_rule_bias", "rule_bias_variance", "mean_essential_inputs")
        ),
    }

    grouped = {}
    for fraction in sorted({float(r["canalizing_fraction"]) for r in rows}):
        subset = [r for r in rows if float(r["canalizing_fraction"]) == fraction]
        grouped[str(fraction)] = {
            "n_networks": len(subset),
            **{
                k: float(statistics.mean(float(r[k]) for r in subset))
                for k in [
                    "mean_rule_bias", "attractor_count", "periodic_attractor_count",
                    "mean_cycle_length", "basin_entropy_bits", "derrida_value",
                    "largest_basin_fraction",
                ]
            },
        }

    summary = {
        "experiment": "exact function-uniform 4-node Boolean network ensemble",
        "n_nodes": N,
        "regulators_per_node": 2,
        "topology": "fixed directed circulant: node i reads (i-1) mod 4 and (i-2) mod 4",
        "local_function_class": "all 16 two-input Boolean truth tables, equally enumerated at every node",
        "n_networks": len(rows),
        "update_semantics": "synchronous",
        "metrics": "exact attractor/basin census and exact one-bit Derrida perturbation average",
        "mean_metrics": {k: float(statistics.mean(float(r[k]) for r in rows)) for k in keys},
        "correlations": corr_map,
        "descriptive_ols": regressions,
        "exact_matched_comparisons": matched_comparisons,
        "stratified_by_canalizing_fraction": grouped,
        "limitations": [
            "four-node synthetic topology only; not a curated biological model",
            "exhaustive local-rule enumeration for two-input functions, not a reproduction of BoolForge",
            "synchronous deterministic update only",
            "OLS describes this finite ensemble and does not identify causal biological effects",
            "no computational task or wet-lab outcome is included",
            "mean rule bias averages to 0.5 across the ensemble but varies across individual networks",
        ],
    }
    summary_path = OUT / "exact_function_uniform_4node_ensemble_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "n_networks": len(rows),
        "canalization_derrida_r": corr_map["canalizing_fraction"]["derrida_value"],
        "canalization_adjusted_beta": regressions["derrida_value"]["standardized_coefficients"]["canalizing_fraction"],
        "adjusted_r_squared": regressions["derrida_value"]["r_squared"],
        "matched_strata": {
            key: value["n_matched_strata"] for key, value in matched_comparisons.items()
        },
        "csv": str(csv_path),
        "summary": str(summary_path),
    }, indent=2))


if __name__ == "__main__":
    main()
