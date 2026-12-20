#!/usr/bin/env python3
"""Independent Fraction-arithmetic verifier for the SDCB pole-swap bridge."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path
from typing import Any


def rational(value: str) -> Fraction:
    return Fraction(value)


def matvec(matrix: list[list[Fraction]], vector: list[Fraction]) -> list[Fraction]:
    return [sum((entry * value for entry, value in zip(row, vector)), Fraction(0)) for row in matrix]


def trace(
    world: dict[str, Any],
    port: str,
    inputs: list[Fraction],
    initial_state: list[Fraction] | None = None,
) -> list[Fraction]:
    matrix = [[rational(value) for value in row] for row in world[f"A_{port}"]]
    control = [rational(value) for value in world[f"B_{port}"]]
    output = [rational(value) for value in world["C"]]
    state = list(initial_state) if initial_state is not None else [Fraction(0) for _ in control]
    values = [sum((c * x for c, x in zip(output, state)), Fraction(0))]
    for input_value in inputs:
        next_state = matvec(matrix, state)
        state = [x + b * input_value for x, b in zip(next_state, control)]
        values.append(sum((c * x for c, x in zip(output, state)), Fraction(0)))
    return values


def rank(matrix: list[list[Fraction]]) -> int:
    values = [row[:] for row in matrix]
    if not values:
        return 0
    rows, columns = len(values), len(values[0])
    pivot_row = 0
    for column in range(columns):
        pivot = next((r for r in range(pivot_row, rows) if values[r][column] != 0), None)
        if pivot is None:
            continue
        values[pivot_row], values[pivot] = values[pivot], values[pivot_row]
        divisor = values[pivot_row][column]
        values[pivot_row] = [entry / divisor for entry in values[pivot_row]]
        for row in range(rows):
            if row == pivot_row:
                continue
            factor = values[row][column]
            values[row] = [
                entry - factor * pivot_entry
                for entry, pivot_entry in zip(values[row], values[pivot_row])
            ]
        pivot_row += 1
        if pivot_row == rows:
            break
    return pivot_row


def observability_rank(world: dict[str, Any], port: str = "upstream") -> int:
    a = [[rational(value) for value in row] for row in world[f"A_{port}"]]
    c = [rational(value) for value in world["C"]]
    ca = [
        sum((c[k] * a[k][column] for k in range(len(c))), Fraction(0))
        for column in range(len(c))
    ]
    return rank([c, ca])


def verify(path: Path) -> dict[str, Any]:
    fixture = json.loads(path.read_text(encoding="utf-8"))
    if fixture.get("schema_version") != "sdcb-pole-swap-input-port-v1":
        raise AssertionError("unexpected fixture schema version")
    worlds = fixture["worlds"]
    if len(worlds) != 2:
        raise AssertionError("expected exactly two frozen candidate worlds")

    # Pole-swap identity: common numerator and denominator coefficients.
    coefficients = []
    for world in worlds:
        a = rational(world["process_retention"])
        d = rational(world["sensor_retention"])
        coefficients.append(((1 - a) * (1 - d), a + d, a * d))
        if observability_rank(world, "upstream") != 2:
            raise AssertionError(f"expected upstream full state observability for {world['id']}")
        if observability_rank(world, "sensor_inlet") != 1:
            raise AssertionError(f"expected sensor-only rank one at inlet for {world['id']}")
    if coefficients[0] != coefficients[1]:
        raise AssertionError("upstream transfer-function coefficients differ")
    if coefficients[0] != (Fraction(3, 8), Fraction(3, 4), Fraction(1, 8)):
        raise AssertionError("unexpected frozen upstream transfer coefficients")

    delta = rational(fixture["noise_bound"]["value"])
    impulse = [Fraction(1), Fraction(0), Fraction(0)]
    upstream = [trace(world, "upstream", impulse) for world in worlds]
    inlet = [trace(world, "sensor_inlet", impulse) for world in worlds]

    expected_upstream = [Fraction(0), Fraction(0), Fraction(3, 8), Fraction(9, 32)]
    expected_inlet = [
        [Fraction(0), Fraction(3, 4), Fraction(3, 16), Fraction(3, 64)],
        [Fraction(0), Fraction(1, 2), Fraction(1, 4), Fraction(1, 8)],
    ]
    if upstream != [expected_upstream, expected_upstream]:
        raise AssertionError("upstream impulse known answer mismatch")
    if inlet != expected_inlet:
        raise AssertionError("sensor-inlet step known answer mismatch")
    for world, expected in zip(worlds, expected_inlet):
        # Nonzero hidden process state must not leak into sensor-inlet observations.
        nonzero_process = trace(world, "sensor_inlet", impulse, [Fraction(1), Fraction(0)])
        if nonzero_process != expected:
            raise AssertionError("sensor-inlet port did not isolate the process state")

    upstream_separation = max(abs(x - y) for x, y in zip(*upstream))
    inlet_separation = max(abs(x - y) for x, y in zip(*inlet))
    upstream_margin = upstream_separation - 2 * delta
    inlet_margin = inlet_separation - 2 * delta
    if upstream_margin != Fraction(-1, 32):
        raise AssertionError("upstream robust margin mismatch")
    if inlet_margin != Fraction(7, 32):
        raise AssertionError("sensor-inlet robust margin mismatch")

    # Metamorphic control: 128 deterministic dyadic upstream waveforms.
    sequence_count = 0
    for seed in range(128):
        inputs = [
            Fraction(((seed * 37 + step * 19 + step * step) % 17) - 8, 8)
            for step in range(12)
        ]
        if trace(worlds[0], "upstream", inputs) != trace(worlds[1], "upstream", inputs):
            raise AssertionError(f"upstream transfer metamorphic failure at seed {seed}")
        sequence_count += 1

    # Adversarial bounded-noise controls: true world remains; alternative
    # remains compatible upstream and is excluded after the inlet step.
    noise_levels = (-delta, Fraction(0), delta)
    receipt_cases = 0
    for port in ("upstream", "sensor_inlet"):
        for true_index, true_world in enumerate(worlds):
            baseline = trace(true_world, port, impulse)
            for seed in range(128):
                noise = [noise_levels[(seed + index) % 3] for index in range(len(baseline))]
                observed = [value + error for value, error in zip(baseline, noise)]
                compatible = []
                for candidate in worlds:
                    prediction = trace(candidate, port, impulse)
                    if all(abs(pred - obs) <= delta for pred, obs in zip(prediction, observed)):
                        compatible.append(candidate["id"])
                if port == "upstream":
                    if len(compatible) != 2:
                        raise AssertionError("upstream control made a false unique claim")
                elif compatible != [true_world["id"]]:
                    raise AssertionError("sensor-inlet control did not resolve true world")
                receipt_cases += 1

    # Exact practical-identifiability frontier: maximum inlet-step separation
    # equals the pole gap; a zero margin is deliberately not treated as unique.
    frontier = []
    for gap_text in ("1/4", "1/16", "1/32", "1/64"):
        gap = rational(gap_text)
        d_fast, d_slow = Fraction(1, 2), Fraction(1, 2) - gap
        fast_response = [(1 - d_fast) * d_fast**k for k in range(32)]
        slow_response = [(1 - d_slow) * d_slow**k for k in range(32)]
        separation = max(abs(x - y) for x, y in zip(fast_response, slow_response))
        margin = separation - 2 * delta
        if separation != gap:
            raise AssertionError(f"step-response separation did not equal pole gap {gap}")
        disposition = "SEPARATED" if margin > 0 else ("BOUNDARY" if margin == 0 else "OVERLAP")
        frontier.append({
            "pole_gap": str(gap),
            "noise_bound": str(delta),
            "separation": str(separation),
            "margin": str(margin),
            "disposition": disposition,
        })
    expected_dispositions = ["SEPARATED", "SEPARATED", "BOUNDARY", "OVERLAP"]
    if [row["disposition"] for row in frontier] != expected_dispositions:
        raise AssertionError("near-equivalence frontier disposition mismatch")
    if fixture.get("pole_gap_frontier") != frontier:
        raise AssertionError("machine-readable pole-gap frontier does not match exact replay")

    return {
        "status": "PASS",
        "fixture": str(path),
        "transfer_coefficients": {
            "numerator": str(coefficients[0][0]),
            "denominator": ["1", f"-{coefficients[0][1]}", str(coefficients[0][2])],
        },
        "upstream_observability_rank_each_world": 2,
        "sensor_inlet_observability_rank_each_world": 1,
        "upstream_impulse": [str(x) for x in upstream[0]],
        "sensor_inlet_step_world_a": [str(x) for x in inlet[0]],
        "sensor_inlet_step_world_b": [str(x) for x in inlet[1]],
        "upstream_margin": str(upstream_margin),
        "sensor_inlet_margin": str(inlet_margin),
        "upstream_waveforms_checked": sequence_count,
        "bounded_noise_cases_checked": receipt_cases,
        "pole_gap_frontier": frontier,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fixture",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "docs/research/SDCB_POLE_SWAP_INPUT_PORT_BRIDGE_V1.json",
    )
    args = parser.parse_args()
    result = verify(args.fixture)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
