#!/usr/bin/env python3
"""Exact occupancy-weighted TV composition for sequential handoff laws.

For a reference sequential process P and approximate process Q, a telescoping
hybrid argument bounds the final path-law TV by the sum of local row errors
weighted by the reference probability of reaching each handoff:
    TV(P_path, Q_path) <= sum_i Pr_P(reach i) * TV(P_i(.), Q_i(.)).
The usual uniform bound sum_i epsilon_i is recovered by replacing each
reach probability with one.

This file verifies the bound on finite rational stage chains, preserving the
joint successful duration alphabet and an explicit absorbing NEVER outcome.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from fractions import Fraction
from pathlib import Path

SEED = 0x0CC0A7
REACHABILITY_TOLERANCE = 0

class VerificationError(ValueError):
    pass

def require(ok: bool, message: str) -> None:
    if not ok:
        raise VerificationError(message)

def tv_distance(p: dict, q: dict) -> Fraction:
    require(set(p) == set(q), "output alphabets must match exactly")
    require(sum(p.values(), Fraction(0)) == 1, "left law not normalized")
    require(sum(q.values(), Fraction(0)) == 1, "right law not normalized")
    return sum((abs(p[x] - q[x]) for x in p), Fraction(0)) / 2

def validate_row(row: dict[str, Fraction]) -> None:
    require(set(row) == {"GOAL@1", "GOAL@2", "NEVER"}, "wrong joint outcome alphabet")
    require(all(isinstance(x, Fraction) and x >= 0 for x in row.values()),
            "row masses must be nonnegative exact rationals")
    require(sum(row.values(), Fraction(0)) == 1, "stage row must be exactly normalized")

def compose_route(rows: tuple[dict[str, Fraction], ...]) -> dict[str, Fraction]:
    """Compose sequential rows into total raw duration and terminal NEVER."""
    distribution: dict[int | None, Fraction] = {0: Fraction(1)}
    for row in rows:
        validate_row(row)
        next_distribution: dict[int | None, Fraction] = {}
        for elapsed, mass in distribution.items():
            if elapsed is None:
                next_distribution[None] = next_distribution.get(None, Fraction(0)) + mass
                continue
            for outcome, probability in row.items():
                destination = None if outcome == "NEVER" else elapsed + int(outcome.split("@")[1])
                next_distribution[destination] = (
                    next_distribution.get(destination, Fraction(0)) + mass * probability
                )
        distribution = next_distribution
    result = {
        ("NEVER" if elapsed is None else f"GOAL@{elapsed}"): mass
        for elapsed, mass in distribution.items()
    }
    require(sum(result.values(), Fraction(0)) == 1, "composed route law not normalized")
    return result

def reach_probabilities(reference_rows: tuple[dict[str, Fraction], ...]) -> tuple[Fraction, ...]:
    """Probability of reaching each stage under the reference process."""
    reach = Fraction(1)
    values = []
    for row in reference_rows:
        validate_row(row)
        values.append(reach)
        reach *= row["GOAL@1"] + row["GOAL@2"]
    return tuple(values)

def occupancy_weighted_tv_bound(
    reference_rows: tuple[dict[str, Fraction], ...],
    approximate_rows: tuple[dict[str, Fraction], ...],
) -> dict:
    require(len(reference_rows) == len(approximate_rows), "stage count mismatch")
    reaches = reach_probabilities(reference_rows)
    local_errors = tuple(tv_distance(p, q) for p, q in zip(reference_rows, approximate_rows))
    contributions = tuple(reach * error for reach, error in zip(reaches, local_errors))
    weighted = min(Fraction(1), sum(contributions, Fraction(0)))
    uniform = min(Fraction(1), sum(local_errors, Fraction(0)))
    actual = tv_distance(compose_route(reference_rows), compose_route(approximate_rows))
    return {
        "actual_composed_path_tv": actual,
        "local_row_tv": local_errors,
        "reference_reach_probabilities": reaches,
        "weighted_error_contributions": contributions,
        "occupancy_weighted_tv_bound": weighted,
        "uniform_sum_tv_bound": uniform,
        "weighted_bound_holds": actual <= weighted,
        "weighted_no_worse_than_uniform": weighted <= uniform,
    }

def upper_reach_probabilities(
    empirical_conditional_success: tuple[Fraction, ...],
    row_tv_radii: tuple[Fraction, ...],
) -> tuple[Fraction, ...]:
    """Conservative reach upper bounds from simultaneous row-TV radii.

    Since success is an event in each row's joint destination/time/NEVER
    alphabet, its true probability is at most empirical_success + rho.
    Reach probability to stage i is the product of previous conditional
    success probabilities.
    """
    require(len(empirical_conditional_success) == len(row_tv_radii), "dimension mismatch")
    reach_upper = Fraction(1)
    values = []
    for success, radius in zip(empirical_conditional_success, row_tv_radii):
        require(0 <= success <= 1 and 0 <= radius <= 1, "invalid success/radius")
        values.append(reach_upper)
        reach_upper *= min(Fraction(1), success + radius)
    return tuple(values)

def weighted_bound_with_reach_uncertainty(
    local_error_radii: tuple[Fraction, ...],
    empirical_conditional_success: tuple[Fraction, ...],
    reach_tv_radii: tuple[Fraction, ...],
) -> dict:
    reach_upper = upper_reach_probabilities(empirical_conditional_success, reach_tv_radii)
    require(len(local_error_radii) == len(reach_upper), "local error dimension mismatch")
    bound = min(Fraction(1), sum(
        (reach * error for reach, error in zip(reach_upper, local_error_radii)),
        Fraction(0),
    ))
    return {
        "reach_upper_probabilities": reach_upper,
        "weighted_error_contributions": tuple(
            (reach * error for reach, error in zip(reach_upper, local_error_radii))
        ),
        "occupancy_weighted_tv_bound": bound,
    }

def random_row(rng: random.Random) -> dict[str, Fraction]:
    weights = [rng.randint(0, 10) for _ in range(3)]
    if sum(weights) == 0:
        weights[0] = 1
    total = sum(weights)
    return {
        "GOAL@1": Fraction(weights[0], total),
        "GOAL@2": Fraction(weights[1], total),
        "NEVER": Fraction(weights[2], total),
    }

def self_test() -> dict:
    # The first stage almost always fails. Later-stage errors should be
    # charged only by the small probability of reaching those stages.
    reference = (
        {"GOAL@1": Fraction(1, 10), "GOAL@2": Fraction(0), "NEVER": Fraction(9, 10)},
        {"GOAL@1": Fraction(4, 5), "GOAL@2": Fraction(1, 10), "NEVER": Fraction(1, 10)},
        {"GOAL@1": Fraction(9, 10), "GOAL@2": Fraction(1, 20), "NEVER": Fraction(1, 20)},
    )
    approximate = (
        {"GOAL@1": Fraction(1, 10), "GOAL@2": Fraction(1, 20), "NEVER": Fraction(17, 20)},
        {"GOAL@1": Fraction(3, 5), "GOAL@2": Fraction(1, 5), "NEVER": Fraction(1, 5)},
        {"GOAL@1": Fraction(1, 2), "GOAL@2": Fraction(1, 4), "NEVER": Fraction(1, 4)},
    )
    fixture = occupancy_weighted_tv_bound(reference, approximate)
    require(fixture["weighted_bound_holds"], "weighted bound violated on fixture")
    require(fixture["weighted_no_worse_than_uniform"], "weighted bound exceeds uniform bound")
    require(fixture["occupancy_weighted_tv_bound"] < fixture["uniform_sum_tv_bound"],
            "fixture should demonstrate a strict occupancy-weighted improvement")

    # An unreachable second stage may have a maximally different row without
    # affecting the composed law.
    unreachable_reference = (
        {"GOAL@1": Fraction(0), "GOAL@2": Fraction(0), "NEVER": Fraction(1)},
        {"GOAL@1": Fraction(1), "GOAL@2": Fraction(0), "NEVER": Fraction(0)},
    )
    unreachable_approximate = (
        {"GOAL@1": Fraction(0), "GOAL@2": Fraction(0), "NEVER": Fraction(1)},
        {"GOAL@1": Fraction(0), "GOAL@2": Fraction(0), "NEVER": Fraction(1)},
    )
    dead = occupancy_weighted_tv_bound(unreachable_reference, unreachable_approximate)
    require(dead["actual_composed_path_tv"] == 0, "unreachable row changed the route law")
    require(dead["occupancy_weighted_tv_bound"] == 0, "unreachable row should add zero weighted error")
    require(dead["uniform_sum_tv_bound"] == 1, "uniform bound should pay for unreachable row")

    # Reach upper bounds must contain true reach mass whenever each success
    # probability is covered by the corresponding row event-TV radius.
    true_success = (Fraction(1, 2), Fraction(2, 3), Fraction(1, 4))
    empirical_success = (Fraction(9, 20), Fraction(3, 5), Fraction(1, 5))
    radii = (Fraction(1, 20), Fraction(1, 15), Fraction(1, 20))
    upper = upper_reach_probabilities(empirical_success, radii)
    exact = reach_probabilities(tuple(
        {"GOAL@1": p, "GOAL@2": Fraction(0), "NEVER": 1-p}
        for p in true_success
    ))
    require(all(t <= u for t, u in zip(exact, upper)), "upper reach probability is not conservative")

    print("PASS exact occupancy-weighted TV bound on low-reach route")
    print("PASS unreachable high-error row contributes exactly zero")
    print("PASS empirical success + TV radii conservatively bound reach probabilities")
    return {
        "status": "PASS",
        "fixture_actual_tv": str(fixture["actual_composed_path_tv"]),
        "fixture_weighted_bound": str(fixture["occupancy_weighted_tv_bound"]),
        "fixture_uniform_bound": str(fixture["uniform_sum_tv_bound"]),
        "unreachable_actual_tv": str(dead["actual_composed_path_tv"]),
        "unreachable_weighted_bound": str(dead["occupancy_weighted_tv_bound"]),
        "unreachable_uniform_bound": str(dead["uniform_sum_tv_bound"]),
        "upper_reach_probabilities": [str(x) for x in upper],
    }

def property_oracle(cases: int, seed: int = SEED) -> dict:
    rng = random.Random(seed)
    maximum_actual = Fraction(0)
    maximum_weighted = Fraction(0)
    maximum_uniform = Fraction(0)
    strict_tightenings = 0
    for case in range(cases):
        stages = rng.randint(1, 8)
        reference = tuple(random_row(rng) for _ in range(stages))
        approximate = tuple(random_row(rng) for _ in range(stages))
        result = occupancy_weighted_tv_bound(reference, approximate)
        require(result["weighted_bound_holds"], f"weighted bound failed in case {case}")
        require(result["weighted_no_worse_than_uniform"], f"uniform dominance failed in case {case}")
        maximum_actual = max(maximum_actual, result["actual_composed_path_tv"])
        maximum_weighted = max(maximum_weighted, result["occupancy_weighted_tv_bound"])
        maximum_uniform = max(maximum_uniform, result["uniform_sum_tv_bound"])
        if result["occupancy_weighted_tv_bound"] < result["uniform_sum_tv_bound"]:
            strict_tightenings += 1
    return {
        "status": "PASS",
        "cases": cases,
        "seed": f"0x{seed:X}",
        "maximum_actual_composed_tv": str(maximum_actual),
        "maximum_weighted_tv_bound": str(maximum_weighted),
        "maximum_uniform_tv_bound": str(maximum_uniform),
        "strictly_tighter_weighted_cases": strict_tightenings,
    }

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=5000)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    fixture = self_test()
    property_result = property_oracle(args.cases)
    result = {"fixture": fixture, "generated_property_oracle": property_result}
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")

if __name__ == "__main__":
    main()
