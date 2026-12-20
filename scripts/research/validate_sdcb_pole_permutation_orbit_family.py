#!/usr/bin/env python3
"""Independent exact-arithmetic verifier for SDCB pole-permutation orbits."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from itertools import permutations
from math import factorial
from pathlib import Path
from typing import Any


def q(value: str) -> Fraction:
    return Fraction(value)


def matrix_for(order: tuple[Fraction, ...], port: str) -> tuple[list[list[Fraction]], list[Fraction], list[Fraction]]:
    n = len(order)
    a = [[Fraction(0) for _ in range(n)] for _ in range(n)]
    b = [Fraction(0) for _ in range(n)]
    c = [Fraction(0) for _ in range(n)]
    c[-1] = Fraction(1)

    for stage, pole in enumerate(order):
        a[stage][stage] = pole
        if port == "upstream":
            if stage > 0:
                a[stage][stage - 1] = 1 - pole
            if stage == 0:
                b[stage] = 1 - pole
        elif port == "sensor_inlet":
            if stage == n - 1:
                b[stage] = 1 - pole
        else:
            raise ValueError(f"unknown port: {port}")
    return a, b, c


def matvec(a: list[list[Fraction]], x: list[Fraction]) -> list[Fraction]:
    return [
        sum((value * state for value, state in zip(row, x)), Fraction(0))
        for row in a
    ]


def trace(
    order: tuple[Fraction, ...],
    port: str,
    inputs: list[Fraction],
    initial_state: list[Fraction] | None = None,
) -> list[Fraction]:
    a, b, c = matrix_for(order, port)
    x = list(initial_state) if initial_state is not None else [Fraction(0)] * len(order)
    out = [sum((value * state for value, state in zip(c, x)), Fraction(0))]
    for u in inputs:
        ax = matvec(a, x)
        x = [value + control * u for value, control in zip(ax, b)]
        out.append(sum((value * state for value, state in zip(c, x)), Fraction(0)))
    return out


def rank(a: list[list[Fraction]]) -> int:
    if not a:
        return 0
    values = [row[:] for row in a]
    rows, cols = len(values), len(values[0])
    pivot_row = 0
    for col in range(cols):
        pivot = next((r for r in range(pivot_row, rows) if values[r][col]), None)
        if pivot is None:
            continue
        values[pivot_row], values[pivot] = values[pivot], values[pivot_row]
        divisor = values[pivot_row][col]
        values[pivot_row] = [x / divisor for x in values[pivot_row]]
        for row in range(rows):
            if row == pivot_row:
                continue
            factor = values[row][col]
            values[row] = [
                x - factor * y
                for x, y in zip(values[row], values[pivot_row])
            ]
        pivot_row += 1
        if pivot_row == rows:
            break
    return pivot_row


def observability_rank(order: tuple[Fraction, ...], port: str) -> int:
    a, _, c = matrix_for(order, port)
    n = len(order)
    power = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    rows = []
    for _ in range(n):
        rows.append([
            sum((c[k] * power[k][j] for k in range(n)), Fraction(0))
            for j in range(n)
        ])
        next_power = [[Fraction(0) for _ in range(n)] for _ in range(n)]
        for i in range(n):
            for j in range(n):
                next_power[i][j] = sum(
                    (a[i][k] * power[k][j] for k in range(n)),
                    Fraction(0),
                )
        power = next_power
    return rank(rows)


def transfer_coefficients(poles: tuple[Fraction, ...]) -> tuple[Fraction, list[Fraction]]:
    numerator = Fraction(1)
    denominator = [Fraction(1)]
    for pole in poles:
        numerator *= 1 - pole
        updated = [Fraction(0)] * (len(denominator) + 1)
        for index, coefficient in enumerate(denominator):
            updated[index] += coefficient
            updated[index + 1] -= pole * coefficient
        denominator = updated
    return numerator, denominator


def check_case(case: dict[str, Any], noise: Fraction) -> dict[str, Any]:
    poles = tuple(q(value) for value in case["poles"])
    orders = list(permutations(poles))
    n = len(poles)
    if len(orders) != factorial(n):
        raise AssertionError("permutation denominator mismatch")

    numerator, denominator = transfer_coefficients(poles)
    if str(numerator) != case["upstream_numerator"]:
        raise AssertionError(f"n={n} upstream numerator fixture mismatch")
    if [str(value) for value in denominator] != case["upstream_denominator"]:
        raise AssertionError(f"n={n} denominator fixture mismatch")

    # Structural upstream equivalence for 128 dyadic, persistently exciting inputs.
    waveform_count = 0
    for seed in range(128):
        inputs = [
            Fraction(((seed * 37 + step * 19 + step * step) % 17) - 8, 8)
            for step in range(16)
        ]
        observed = trace(orders[0], "upstream", inputs)
        for order in orders[1:]:
            if trace(order, "upstream", inputs) != observed:
                raise AssertionError(f"n={n} upstream permutation mismatch at seed={seed}")
        waveform_count += 1

    upstream_ranks = {observability_rank(order, "upstream") for order in orders}
    inlet_ranks = {observability_rank(order, "sensor_inlet") for order in orders}
    if upstream_ranks != {n} or inlet_ranks != {1}:
        raise AssertionError(f"n={n} observability rank controls failed")

    # The sensor-inlet observation law depends only on the final pole.
    grouped: dict[Fraction, list[tuple[Fraction, ...]]] = {}
    for order in orders:
        grouped.setdefault(order[-1], []).append(order)
    expected_class_size = factorial(n - 1)
    if len(grouped) != n or any(len(group) != expected_class_size for group in grouped.values()):
        raise AssertionError(f"n={n} quotient class cardinality mismatch")

    inlet_inputs = [Fraction(1)] + [Fraction(0)] * (n - 1)
    inlet_representatives = {}
    for sensor_pole, group in grouped.items():
        reference = trace(group[0], "sensor_inlet", inlet_inputs)
        for order in group[1:]:
            if trace(order, "sensor_inlet", inlet_inputs) != reference:
                raise AssertionError(f"n={n} sensor-inlet process-order leakage")
        inlet_representatives[str(sensor_pole)] = [str(value) for value in reference]

    unique_sensor_poles = sorted(grouped)
    minimum_gap = min(
        abs(unique_sensor_poles[i] - unique_sensor_poles[j])
        for i in range(n)
        for j in range(i + 1, n)
    )
    target_margin = minimum_gap - 2 * noise
    if str(minimum_gap) != case["minimum_sensor_pole_gap"]:
        raise AssertionError(f"n={n} minimum pole gap mismatch")
    if str(target_margin) != case["target_projection_margin"]:
        raise AssertionError(f"n={n} target projection margin mismatch")
    if target_margin <= 0:
        raise AssertionError(f"n={n} fixture should be robustly separated")

    # Every bounded endpoint-noise pattern preserves the target sensor pole.
    bounded_noise_cases = 0
    noise_values = (-noise, Fraction(0), noise)
    for order in orders:
        true_trace = trace(order, "sensor_inlet", inlet_inputs)
        for seed, endpoint in enumerate(noise_values):
            errors = [
                endpoint if (index + seed) % 2 == 0 else -endpoint
                for index in range(len(true_trace))
            ]
            observed = [value + error for value, error in zip(true_trace, errors)]
            compatible = []
            for candidate in orders:
                candidate_trace = trace(candidate, "sensor_inlet", inlet_inputs)
                if all(
                    abs(prediction - observation) <= noise
                    for prediction, observation in zip(candidate_trace, observed)
                ):
                    compatible.append(candidate)
            projected = sorted({candidate[-1] for candidate in compatible})
            if projected != [order[-1]]:
                raise AssertionError(f"n={n} bounded-noise sensor-pole projection failed")
            bounded_noise_cases += 1

    return {
        "state_count": n,
        "permutation_count": len(orders),
        "inlet_equivalence_class_size": expected_class_size,
        "upstream_observability_rank": next(iter(upstream_ranks)),
        "inlet_observability_rank": next(iter(inlet_ranks)),
        "upstream_waveforms_checked": waveform_count,
        "bounded_noise_projection_cases": bounded_noise_cases,
        "minimum_sensor_pole_gap": str(minimum_gap),
        "target_projection_margin": str(target_margin),
        "upstream_numerator": str(numerator),
        "upstream_denominator": [str(value) for value in denominator],
        "sensor_inlet_representatives": inlet_representatives,
    }


def verify(path: Path) -> dict[str, Any]:
    fixture = json.loads(path.read_text(encoding="utf-8"))
    if fixture.get("schema_version") != "sdcb-pole-permutation-orbit-family-v1":
        raise AssertionError("unexpected fixture schema version")
    noise = q(fixture["sensor_noise_bound"])

    results = [check_case(case, noise) for case in fixture["cases"]]
    for result, case in zip(results, fixture["cases"]):
        for key in (
            "state_count", "permutation_count", "inlet_equivalence_class_size",
            "upstream_observability_rank", "inlet_observability_rank",
            "minimum_sensor_pole_gap", "target_projection_margin",
            "upstream_numerator", "upstream_denominator",
        ):
            if result[key] != case[key]:
                raise AssertionError(f"fixture {key} mismatch for n={case['state_count']}")

    near = fixture["near_equivalence"]
    near_poles = tuple(q(value) for value in near["poles"])
    near_gap = abs(near_poles[0] - near_poles[1])
    near_margin = near_gap - 2 * q(near["sensor_noise_bound"])
    if str(near_gap) != near["pole_gap"] or str(near_margin) != near["target_projection_margin"]:
        raise AssertionError("near-equivalence fixture margin mismatch")
    near_orders = list(permutations(near_poles))
    near_inputs = [Fraction(1), Fraction(0)]
    near_a = trace(near_orders[0], "sensor_inlet", near_inputs)
    near_b = trace(near_orders[1], "sensor_inlet", near_inputs)
    midpoint = [(a + b) / 2 for a, b in zip(near_a, near_b)]
    bound = q(near["sensor_noise_bound"])
    if not all(abs(a - m) <= bound and abs(b - m) <= bound
               for a, b, m in zip(near_a, near_b, midpoint)):
        raise AssertionError("near-equivalence midpoint should fit both candidate laws")
    if len({order[-1] for order in near_orders}) != near["midpoint_observation_support_size"]:
        raise AssertionError("near-equivalence support-size control failed")

    boundary = fixture["boundary"]
    boundary_poles = tuple(q(value) for value in boundary["poles"])
    boundary_gap = abs(boundary_poles[0] - boundary_poles[1])
    boundary_margin = boundary_gap - 2 * q(boundary["sensor_noise_bound"])
    if str(boundary_margin) != boundary["target_projection_margin"] or boundary_margin != 0:
        raise AssertionError("zero-margin boundary fixture mismatch")
    boundary_orders = list(permutations(boundary_poles))
    boundary_a = trace(boundary_orders[0], "sensor_inlet", near_inputs)
    boundary_b = trace(boundary_orders[1], "sensor_inlet", near_inputs)
    boundary_midpoint = [(a + b) / 2 for a, b in zip(boundary_a, boundary_b)]
    boundary_bound = q(boundary["sensor_noise_bound"])
    if not all(abs(a - m) <= boundary_bound and abs(b - m) <= boundary_bound
               for a, b, m in zip(boundary_a, boundary_b, boundary_midpoint)):
        raise AssertionError("zero-margin midpoint must not justify unique identification")

    return {
        "status": "PASS",
        "fixture": str(path),
        "family_results": results,
        "near_equivalence": {
            "pole_gap": str(near_gap),
            "margin": str(near_margin),
            "midpoint_support_size": near["midpoint_observation_support_size"],
            "disposition": near["expected_disposition"],
        },
        "boundary": {
            "pole_gap": str(boundary_gap),
            "margin": str(boundary_margin),
            "disposition": boundary["expected_disposition"],
        },
        "total_upstream_waveforms": sum(result["upstream_waveforms_checked"] for result in results),
        "total_bounded_noise_projection_cases": sum(
            result["bounded_noise_projection_cases"] for result in results
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fixture",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "docs/research/SDCB_POLE_PERMUTATION_ORBIT_FAMILY_V1.json",
    )
    args = parser.parse_args()
    print(json.dumps(verify(args.fixture), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
