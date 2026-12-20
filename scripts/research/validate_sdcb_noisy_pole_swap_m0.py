#!/usr/bin/env python3
"""Independent exact verifier for the SDCB noisy pole-swap M0 fixture.

Uses only the Python standard library and fractions.Fraction. This is a
closed-form monotone-likelihood-ratio reference for the frozen binomial
families, not a general minimax LP solver or a continuous-family guarantee.
"""
from __future__ import annotations

import json
import math
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "docs/research/SDCB_NOISY_POLE_SWAP_M0_V1.json"


def frac(value: str) -> Fraction:
    return Fraction(value)


def binomial_masses(n: int, p: Fraction) -> list[Fraction]:
    return [Fraction(math.comb(n, k)) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]


def monotone_lrt(n: int, p0: Fraction, p1: Fraction, alpha: Fraction) -> dict[str, Any]:
    if not (0 < p0 < p1 < 1):
        raise ValueError("the frozen one-sided LRT requires 0 < p0 < p1 < 1")
    null = binomial_masses(n, p0)
    alt = binomial_masses(n, p1)
    phi = [Fraction(0) for _ in range(n + 1)]
    remaining = alpha
    boundary = None

    # The binomial likelihood ratio is strictly increasing in the count k.
    for k in range(n, -1, -1):
        if remaining <= 0:
            break
        take = min(Fraction(1), remaining / null[k])
        phi[k] = take
        remaining -= take * null[k]
        if 0 < take < 1:
            boundary = k
            break
        if take == 1 and remaining == 0:
            # Exact size may be attained without randomization. Use the
            # lowest fully included count as the dual threshold.
            boundary = k
            break

    if remaining != 0:
        raise AssertionError("failed to spend the exact size budget")
    if boundary is None:
        raise AssertionError("no rejection boundary found")

    size = sum(phi[k] * null[k] for k in range(n + 1))
    power = sum(phi[k] * alt[k] for k in range(n + 1))
    dual_weight = alt[boundary] / null[boundary]
    # Exact one-null/one-alternative dual. At the boundary p1-w*q1=0;
    # above it the positive part is active and below it the negative part.
    dual_upper = alpha * dual_weight + sum(
        max(Fraction(0), alt[k] - dual_weight * null[k]) for k in range(n + 1)
    )
    return {
        "n": n,
        "p0": p0,
        "p1": p1,
        "alpha": alpha,
        "phi": phi,
        "boundary_k": boundary,
        "boundary_randomization": phi[boundary],
        "size": size,
        "power": power,
        "dual_weight": dual_weight,
        "dual_upper": dual_upper,
        "gap": dual_upper - power,
    }


def eval_test(n: int, phi: list[Fraction], p: Fraction) -> Fraction:
    return sum(phi[k] * mass for k, mass in enumerate(binomial_masses(n, p)))


def s(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def check_case(case: dict[str, Any]) -> dict[str, Any]:
    result = monotone_lrt(
        int(case["n"]), frac(case["p0"]), frac(case["p1"]), frac(case["alpha"])
    )
    expected = {
        "boundary_k": int(case["expected"]["boundary_k"]),
        "boundary_randomization": frac(case["expected"]["boundary_randomization"]),
        "size": frac(case["expected"]["size"]),
        "power": frac(case["expected"]["power"]),
        "dual_weight": frac(case["expected"]["dual_weight"]),
        "dual_upper": frac(case["expected"]["dual_upper"]),
        "gap": frac(case["expected"]["gap"]),
    }
    for key, expected_value in expected.items():
        if result[key] != expected_value:
            raise AssertionError(f"{case['id']}: {key}: {result[key]} != {expected_value}")

    # The finite nuisance sets are monotone in p. A nondecreasing rejection
    # function therefore has maximal null size at max(p0) and minimal
    # alternative power at min(p1).
    null_members = [frac(x) for x in case.get("null_family", [case["p0"]])]
    alt_members = [frac(x) for x in case.get("alternative_family", [case["p1"]])]
    member_sizes = {s(p): eval_test(result["n"], result["phi"], p) for p in null_members}
    member_powers = {s(p): eval_test(result["n"], result["phi"], p) for p in alt_members}
    if max(member_sizes.values()) > result["alpha"]:
        raise AssertionError(f"{case['id']}: a null member violates size")
    if min(member_powers.values()) != result["power"]:
        raise AssertionError(f"{case['id']}: alternative least-favourable member mismatch")
    if result["gap"] != 0:
        raise AssertionError(f"{case['id']}: nonzero exact primal-dual gap")

    return {
        "id": case["id"],
        "n": result["n"],
        "worst_null_size": s(max(member_sizes.values())),
        "worst_alternative_power": s(min(member_powers.values())),
        "power_decimal": float(result["power"]),
        "boundary_k": result["boundary_k"],
        "boundary_randomization": s(result["boundary_randomization"]),
        "dual_weight": s(result["dual_weight"]),
        "dual_upper": s(result["dual_upper"]),
        "gap": s(result["gap"]),
        "null_member_sizes": {key: s(value) for key, value in member_sizes.items()},
        "alternative_member_powers": {key: s(value) for key, value in member_powers.items()},
    }



def check_convex_mixture_overlap(control: dict[str, Any], alpha: Fraction) -> dict[str, Any]:
    null_laws = [
        [frac(value) for value in member["law"]]
        for member in control["null_members"]
    ]
    alternative_law = [frac(value) for value in control["alternative_law"]]
    weights = [frac(value) for value in control["least_favourable_null_mixture_weights"]]
    phi = [frac(value) for value in control["test"]["rejection_probability_by_outcome"]]

    if not null_laws or len(null_laws) != len(weights):
        raise AssertionError("mixture-overlap null-family/weight mismatch")
    if any(len(law) != len(alternative_law) for law in null_laws):
        raise AssertionError("mixture-overlap outcome-space mismatch")
    if sum(weights, Fraction(0)) != 1:
        raise AssertionError("least-favourable null weights must sum to one")
    if any(sum(law, Fraction(0)) != 1 for law in null_laws + [alternative_law]):
        raise AssertionError("observation laws must be normalized")
    if len(phi) != len(alternative_law) or any(not (0 <= value <= 1) for value in phi):
        raise AssertionError("invalid overlap-control test")

    mixture_law = [
        sum((weight * law[outcome] for weight, law in zip(weights, null_laws)), Fraction(0))
        for outcome in range(len(alternative_law))
    ]
    if mixture_law != alternative_law:
        raise AssertionError("declared convex-hull overlap witness does not match")
    tv = sum((abs(left - right) for left, right in zip(mixture_law, alternative_law)), Fraction(0)) / 2
    member_sizes = [
        sum((phi[o] * law[o] for o in range(len(phi))), Fraction(0))
        for law in null_laws
    ]
    alternative_power = sum(
        (phi[o] * alternative_law[o] for o in range(len(phi))), Fraction(0)
    )
    dual_weight_sum = sum(weights, Fraction(0))
    dual_objective = alpha * dual_weight_sum + sum(
        (max(Fraction(0), alternative_law[o] - mixture_law[o]) for o in range(len(phi))),
        Fraction(0),
    )
    if tv != 0 or max(member_sizes) > alpha:
        raise AssertionError("mixture-overlap witness or null feasibility failed")
    if alternative_power != alpha or dual_objective != alpha:
        raise AssertionError("overlap primal/dual certificate did not close at alpha")
    if dual_objective - alternative_power != 0:
        raise AssertionError("overlap primal-dual gap is nonzero")

    # Cross-check every expected-value field frozen in the JSON manifest.
    expected_mixture = [frac(value) for value in control["least_favourable_null_mixture_law"]]
    expected_sizes = [frac(value) for value in control["null_member_sizes"]]
    dual = control["dual_certificate"]
    if mixture_law != expected_mixture or member_sizes != expected_sizes:
        raise AssertionError("mixture witness or per-null sizes differ from manifest")
    if alternative_power != frac(control["alternative_power"]):
        raise AssertionError("alternative power differs from manifest")
    if tv != frac(control["total_variation_distance"]):
        raise AssertionError("total-variation distance differs from manifest")
    if weights != [frac(value) for value in dual["null_mixture_weights"]]:
        raise AssertionError("dual null-mixture weights differ from manifest")
    if dual_weight_sum != frac(dual["sum_of_null_weights"]):
        raise AssertionError("dual weight sum differs from manifest")
    if dual_objective != frac(dual["dual_objective"]):
        raise AssertionError("dual objective differs from manifest")
    if alternative_power != frac(dual["primal_power"]):
        raise AssertionError("primal power differs from manifest")
    if dual_objective - alternative_power != frac(dual["primal_dual_gap"]):
        raise AssertionError("primal-dual gap differs from manifest")
    if alpha != frac(control["maximin_power_upper_bound"]):
        raise AssertionError("maximin power upper bound differs from manifest")

    return {
        "id": control["id"],
        "null_mixture_law": [s(value) for value in mixture_law],
        "alternative_law": [s(value) for value in alternative_law],
        "total_variation_distance": s(tv),
        "null_member_sizes": [s(value) for value in member_sizes],
        "alternative_power": s(alternative_power),
        "dual_objective": s(dual_objective),
        "primal_dual_gap": s(dual_objective - alternative_power),
        "maximin_power_upper_bound": s(alpha),
        "status": control["expected_disposition"],
    }



def check_minimum_sample_frontier(
    frontier: list[dict[str, Any]], alpha: Fraction, target_power: Fraction
) -> list[dict[str, Any]]:
    verified = []
    for row in frontier:
        p0 = frac(row["p0"])
        p1 = frac(row["p1"])
        minimum_n = int(row["minimum_n"])
        current = monotone_lrt(minimum_n, p0, p1, alpha)
        previous = monotone_lrt(minimum_n - 1, p0, p1, alpha)
        expected_current = frac(row["power_at_n"])
        expected_previous = frac(row["power_at_n_minus_1"])
        if current["size"] != alpha or current["power"] != expected_current:
            raise AssertionError(f"frontier p1={p1}: current sample result mismatch")
        if previous["size"] != alpha or previous["power"] != expected_previous:
            raise AssertionError(f"frontier p1={p1}: n-1 result mismatch")
        if current["power"] < target_power or previous["power"] >= target_power:
            raise AssertionError(f"frontier p1={p1}: declared minimum n is not minimal")
        # Verify every smaller positive n, not just n-1, to freeze the
        # minimality claim independently of the monotonicity argument.
        all_prior_below = True
        for n in range(1, minimum_n):
            prior_result = monotone_lrt(n, p0, p1, alpha)
            if prior_result["power"] >= target_power:
                all_prior_below = False
                raise AssertionError(f"frontier p1={p1}: n={n} already reaches target")
        verified.append({
            "p0": s(p0),
            "p1": s(p1),
            "gap": s(p1 - p0),
            "minimum_n": minimum_n,
            "power_at_n": s(current["power"]),
            "power_at_n_decimal": float(current["power"]),
            "power_at_n_minus_1": s(previous["power"]),
            "power_at_n_minus_1_decimal": float(previous["power"]),
            "all_smaller_n_below_target": all_prior_below,
            "exact_primal_dual_gap": s(current["gap"]),
        })
    return verified


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else FIXTURE
    fixture = json.loads(path.read_text(encoding="utf-8"))
    if fixture.get("schema_version") != "sdcb-noisy-pole-swap-m0-v1":
        raise AssertionError("unexpected schema version")

    cases = [check_case(case) for case in fixture["test_cases"]]
    alpha = frac(fixture["model"]["alpha"])
    target_power = frac(fixture["model"]["target_power"])
    sensor16 = next(x for x in cases if x["id"] == "sensor-inlet-n16")
    sensor17 = next(x for x in cases if x["id"] == "sensor-inlet-n17")
    reference3 = next(x for x in cases if x["id"] == "independent-reference-n3")
    reference4 = next(x for x in cases if x["id"] == "independent-reference-n4")
    expanded = next(x for x in cases if x["id"] == "sensor-inlet-expanded-alt-n17")

    assert frac(sensor16["worst_null_size"]) == alpha
    assert frac(sensor16["worst_alternative_power"]) < target_power
    assert frac(sensor17["worst_null_size"]) == alpha
    assert frac(sensor17["worst_alternative_power"]) >= target_power
    assert frac(reference3["worst_alternative_power"]) < target_power
    assert frac(reference4["worst_alternative_power"]) >= target_power
    assert frac(expanded["worst_alternative_power"]) < target_power

    upstream = fixture["model"]["channels"]["upstream"]
    nuisance = fixture["model"]["channels"]["nuisance_only"]
    assert upstream["world_a_probability"] == upstream["world_b_probability"]
    assert nuisance["world_a_probability"] == nuisance["world_b_probability"]
    assert frac(upstream["best_power_upper_bound"]) == alpha
    assert frac(nuisance["best_power_upper_bound"]) == alpha
    overlap = check_convex_mixture_overlap(fixture["convex_mixture_overlap_control"], alpha)
    frontier = check_minimum_sample_frontier(
        fixture["sensor_inlet_minimum_sample_frontier"], alpha, target_power
    )

    output = {
        "status": "PASS_EXACT_SYNTHETIC_M0",
        "fixture": path.name,
        "cases": cases,
        "convex_mixture_overlap": overlap,
        "sensor_inlet_minimum_sample_frontier": frontier,
        "assertions": {
            "sensor_n16_underpowered": True,
            "sensor_n17_meets_80_percent": True,
            "reference_n3_underpowered": True,
            "reference_n4_meets_80_percent": True,
            "expanded_alternative_n17_underpowered": True,
            "all_primal_dual_gaps_zero": True,
            "all_declared_nuisance_members_checked": True,
            "identical_law_controls_bounded_by_alpha": True,
            "convex_mixture_overlap_has_zero_tv_and_power_alpha": True,
            "all_six_frontier_rows_exact_and_minimal": True,
        },
        "claim_boundary": "finite binomial known-answer fixture only; no physical, traceability, continuous-family, policy-oracle, or SOTA qualification",
    }
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())