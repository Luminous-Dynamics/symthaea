#!/usr/bin/env python3
"""Allocate calibration samples by state occupancy and certificate sensitivity.

For fixed finite categorical rows and a predeclared family, minimize the
occupancy-weighted sum of Weissman TV radii under a total sample budget:
    minimize sum_s w_s * rho(n_s)
subject to sum_s n_s = N and n_s >= n_min.
For the Weissman radius rho(n)=c/sqrt(n), marginal reductions diminish with
n, so greedy allocation by weighted one-sample radius reduction is the
optimal integer allocation for equal per-sample costs.

The benchmark compares equal allocation (which targets the uniform sum of
row errors) with occupancy-aware allocation. It uses an oracle reference
occupancy only in this synthetic benchmark; production must substitute a
trusted conservative occupancy upper weight.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import statistics
from fractions import Fraction
from pathlib import Path

STATES = ("S", "M", "B", "C", "G", "N")
CALIBRATION_STATES = ("S", "M", "B", "C")
HORIZON = 10
ALPHA = 0.05
FAMILY_SIZE = len(CALIBRATION_STATES)
OUTCOME_COUNT = len(STATES)
MIN_SAMPLES = 50
BUDGETS = (1_000, 5_000, 10_000, 50_000)
COVERAGE_BUDGET = 10_000
COVERAGE_REPLICATES = 300
SEED = 0xA110CA7E

P = {
    "S": {"S": F(0), "G": F(94,100), "B": F(3,200), "C": F(0), "M": F(8,100), "N": F(9,200)},
    "M": {"S": F(0), "G": F(60,100), "B": F(0), "C": F(0), "M": F(30,100), "N": F(10,100)},
    "B": {"S": F(0), "G": F(0), "B": F(0), "C": F(1), "M": F(0), "N": F(0)},
    "C": {"S": F(0), "G": F(85,100), "B": F(5,100), "C": F(0), "M": F(0), "N": F(10,100)},
    "G": {"S": F(0), "G": F(1), "B": F(0), "C": F(0), "M": F(0), "N": F(0)},
    "N": {"S": F(0), "G": F(0), "B": F(0), "C": F(0), "M": F(0), "N": F(1)},
}

class AllocationError(ValueError):
    pass

def require(ok: bool, message: str) -> None:
    if not ok:
        raise AllocationError(message)

def weissman_radius(n: int, k: int = OUTCOME_COUNT,
                    family_size: int = FAMILY_SIZE,
                    alpha: float = ALPHA) -> float:
    require(n > 0 and k >= 2 and family_size >= 1 and 0 < alpha < 1,
            "invalid Weissman parameters")
    log_term = math.log(((2 ** k) - 2) * family_size / alpha)
    return min(1.0, math.nextafter(math.sqrt(log_term / (2 * n)) + 1e-12, math.inf))

def propagate(occupancy: dict[str, Fraction],
              kernel: dict[str, dict[str, Fraction]]) -> dict[str, Fraction]:
    nxt = {state: Fraction(0) for state in kernel}
    for source, mass in occupancy.items():
        for target, probability in kernel[source].items():
            nxt[target] += mass * probability
    require(sum(nxt.values(), Fraction(0)) == 1, "occupancy failed to normalize")
    return nxt

def occupancy_weights(horizon: int = HORIZON) -> dict[str, float]:
    current = {state: Fraction(int(state == "S")) for state in STATES}
    accumulated = {state: Fraction(0) for state in CALIBRATION_STATES}
    for _ in range(horizon):
        for state in CALIBRATION_STATES:
            accumulated[state] += current[state]
        current = propagate(current, P)
    return {state: float(value) for state, value in accumulated.items()}

def equal_allocation(budget: int, states=CALIBRATION_STATES,
                     minimum: int = MIN_SAMPLES) -> dict[str, int]:
    require(budget >= len(states) * minimum, "budget below minimum sample floor")
    remaining = budget - len(states) * minimum
    quotient, remainder = divmod(remaining, len(states))
    result = {}
    for index, state in enumerate(states):
        result[state] = minimum + quotient + int(index < remainder)
    return result

def greedy_occupancy_allocation(
    budget: int,
    weights: dict[str, float],
    minimum: int = MIN_SAMPLES,
) -> dict[str, int]:
    states = tuple(weights)
    require(budget >= len(states) * minimum, "budget below minimum sample floor")
    allocation = {state: minimum for state in states}
    for _ in range(budget - len(states) * minimum):
        # Marginal objective decrease from allocating one additional sample.
        chosen = max(
            states,
            key=lambda state: weights[state] * (
                weissman_radius(allocation[state])
                - weissman_radius(allocation[state] + 1)
            ),
        )
        allocation[chosen] += 1
    return allocation

def weighted_radius_bound(allocation: dict[str, int],
                          weights: dict[str, float]) -> float:
    return sum(weights[s] * weissman_radius(allocation[s]) for s in allocation)

def uniform_radius_sum(allocation: dict[str, int]) -> float:
    return sum(weissman_radius(n) for n in allocation.values())

def brute_force_optimum(budget: int, weights: tuple[float, ...],
                        minimum: int = 2) -> tuple[float, tuple[int, ...]]:
    """Tiny exact allocation oracle for testing the greedy rule."""
    states = len(weights)
    extra = budget - states * minimum
    best = (math.inf, ())
    def compositions(total: int, dimensions: int):
        if dimensions == 1:
            yield (total,)
            return
        for first in range(total + 1):
            for rest in compositions(total - first, dimensions - 1):
                yield (first,) + rest
    for additions in compositions(extra, states):
        allocation = tuple(minimum + x for x in additions)
        objective = sum(w * weissman_radius(n) for w, n in zip(weights, allocation))
        if objective < best[0]:
            best = (objective, allocation)
    return best

def sample_counts(rng: random.Random, state: str, n: int) -> tuple[int, ...]:
    probabilities = [float(P[state][target]) for target in STATES]
    draws = rng.choices(range(OUTCOME_COUNT), weights=probabilities, k=n)
    return tuple(draws.count(i) for i in range(OUTCOME_COUNT))

def empirical_tv(counts: tuple[int, ...], state: str) -> float:
    n = sum(counts)
    empirical = [count / n for count in counts]
    truth = [float(P[state][target]) for target in STATES]
    return 0.5 * sum(abs(a - b) for a, b in zip(empirical, truth))

def simulate_family_coverage(allocation: dict[str, int], replicates: int) -> dict:
    covered = 0
    row_covered = {state: 0 for state in allocation}
    for replicate in range(replicates):
        rng = random.Random(SEED + replicate)
        family = True
        for state, n in allocation.items():
            counts = sample_counts(rng, state, n)
            ok = empirical_tv(counts, state) <= weissman_radius(n) + 1e-12
            row_covered[state] += int(ok)
            family = family and ok
        covered += int(family)
    return {
        "family_coverage_rate": covered / replicates,
        "family_covered_count": covered,
        "replicates": replicates,
        "row_coverage_rate": {s: row_covered[s] / replicates for s in allocation},
    }

def self_test() -> None:
    weights = (1.0, 0.12, 0.02)
    budget = 12
    brute_objective, brute_allocation = brute_force_optimum(budget, weights, minimum=2)
    greedy = greedy_occupancy_allocation(
        budget,
        {str(i): value for i, value in enumerate(weights)},
        minimum=2,
    )
    greedy_tuple = tuple(greedy[str(i)] for i in range(len(weights)))
    greedy_objective = sum(
        w * weissman_radius(n) for w, n in zip(weights, greedy_tuple)
    )
    require(abs(greedy_objective - brute_objective) < 1e-12,
            "greedy allocation failed exhaustive optimality check")
    require(greedy_tuple == brute_allocation,
            "greedy allocation did not select the optimal integer allocation")
    print("PASS greedy occupancy allocation matches exhaustive integer optimum")

def run() -> dict:
    weights = occupancy_weights()
    results = {}
    for budget in BUDGETS:
        equal = equal_allocation(budget)
        weighted = greedy_occupancy_allocation(budget, weights)
        results[str(budget)] = {
            "equal_allocation": equal,
            "occupancy_weighted_allocation": weighted,
            "equal_weighted_TV_bound": weighted_radius_bound(equal, weights),
            "occupancy_weighted_TV_bound": weighted_radius_bound(weighted, weights),
            "equal_unweighted_TV_sum": uniform_radius_sum(equal),
            "occupancy_allocation_unweighted_TV_sum": uniform_radius_sum(weighted),
            "weighted_bound_reduction": (
                1.0 - weighted_radius_bound(weighted, weights)
                / weighted_radius_bound(equal, weights)
            ),
        }
    equal = equal_allocation(COVERAGE_BUDGET)
    weighted = greedy_occupancy_allocation(COVERAGE_BUDGET, weights)
    coverage = {
        "equal_allocation": simulate_family_coverage(equal, COVERAGE_REPLICATES),
        "occupancy_weighted_allocation": simulate_family_coverage(weighted, COVERAGE_REPLICATES),
    }
    return {
        "experiment": "occupancy_aware_calibration_sample_allocation.v1",
        "status": "PASS",
        "seed": f"0x{SEED:X}",
        "occupancy_horizon": HORIZON,
        "occupancy_visit_weights": weights,
        "confidence_family": {
            "alpha": ALPHA,
            "rows": FAMILY_SIZE,
            "outcomes_per_row": OUTCOME_COUNT,
            "bound": "Weissman finite-alphabet L1 bound converted to TV and Bonferroni over four rows",
        },
        "minimum_samples_per_row": MIN_SAMPLES,
        "budgets": results,
        "coverage_at_budget_10000": coverage,
        "interpretation": {
            "allocator": "Greedy maximization of weighted one-sample reduction in Weissman TV radius; optimal for separable diminishing-returns objective with equal sample cost.",
            "weights": "Exact reference-model cumulative occupancy over the declared finite horizon; oracle weights used for this synthetic design experiment.",
            "not_claimed": [
                "No production occupancy upper-bound integration yet.",
                "No superiority claim against adaptive sampling or active system identification.",
                "No non-iid or drifting row guarantee.",
                "No robot, OGBench or live Symthaea model result.",
            ],
        },
    }

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test()
    if args.self_test:
        return
    result = run()
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")

if __name__ == "__main__":
    main()
