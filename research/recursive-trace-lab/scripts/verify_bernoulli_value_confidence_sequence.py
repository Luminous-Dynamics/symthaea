#!/usr/bin/env python3
"""Anytime Bernoulli confidence sequence for fixed-policy deadline success.

Each independently executed episode produces one binary outcome: success by a
predeclared raw-time deadline or not. A Beta-mixture likelihood-ratio
e-process gives a time-uniform confidence sequence for that fixed policy's
deadline-success probability. Bonferroni covers a predeclared policy family.

This is a direct value-estimation comparator; it does not provide the joint
destination/time/NEVER law needed for compositional handoffs.
"""
from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

PRIOR_A = 0.5
PRIOR_B = 0.5
FAMILY_ALPHA = 0.05
POLICY_FAMILY = 9

class ConfidenceError(ValueError):
    pass

def require(ok: bool, message: str) -> None:
    if not ok:
        raise ConfidenceError(message)

def log_beta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)

def log_mixture_marginal(successes: int, failures: int,
                         prior_a: float = PRIOR_A,
                         prior_b: float = PRIOR_B) -> float:
    return (
        log_beta(successes + prior_a, failures + prior_b)
        - log_beta(prior_a, prior_b)
    )

def log_e_value(successes: int, failures: int, null_p: float) -> float:
    require(0 <= successes and 0 <= failures, "negative Bernoulli count")
    require(0.0 <= null_p <= 1.0, "null probability outside [0,1]")
    if successes and null_p == 0.0:
        return math.inf
    if failures and null_p == 1.0:
        return math.inf
    log_likelihood = 0.0
    if successes:
        log_likelihood += successes * math.log(null_p)
    if failures:
        log_likelihood += failures * math.log1p(-null_p)
    return log_mixture_marginal(successes, failures) - log_likelihood

def _log_likelihood(successes: int, failures: int, p: float) -> float:
    if not 0.0 < p < 1.0:
        if successes and p == 0.0:
            return -math.inf
        if failures and p == 1.0:
            return -math.inf
        if p == 0.0 or p == 1.0:
            return 0.0
    value = 0.0
    if successes:
        value += successes * math.log(p)
    if failures:
        value += failures * math.log1p(-p)
    return value

def _bisect_increasing(fn, lo: float, hi: float, threshold: float) -> float:
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if fn(mid) < threshold:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0

def _bisect_decreasing(fn, lo: float, hi: float, threshold: float) -> float:
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if fn(mid) >= threshold:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0

def bernoulli_confidence_sequence(
    successes: int,
    failures: int,
    delta: float,
    prior_a: float = PRIOR_A,
    prior_b: float = PRIOR_B,
) -> dict:
    """Return a time-uniform confidence interval at the current sample count."""
    require(successes >= 0 and failures >= 0 and successes + failures > 0,
            "at least one Bernoulli observation is required")
    require(0.0 < delta < 1.0, "delta must lie in (0,1)")
    n = successes + failures
    phat = successes / n
    log_marginal = log_beta(successes + prior_a, failures + prior_b) - log_beta(prior_a, prior_b)
    threshold = log_marginal + math.log(delta)
    maximum = _log_likelihood(successes, failures, phat)
    if maximum < threshold - 1e-12:
        return {
            "empty_confidence_set": True,
            "lower": 0.0,
            "upper": 1.0,
            "phat": phat,
            "delta": delta,
            "log_mixture_marginal": log_marginal,
        }

    likelihood = lambda p: _log_likelihood(successes, failures, p)
    lower = 0.0 if successes == 0 else _bisect_increasing(
        likelihood, 1e-15, phat, threshold
    )
    upper = 1.0 if failures == 0 else _bisect_decreasing(
        likelihood, phat, 1.0 - 1e-15, threshold
    )
    return {
        "empty_confidence_set": False,
        "lower": max(0.0, min(1.0, lower)),
        "upper": max(0.0, min(1.0, upper)),
        "phat": phat,
        "delta": delta,
        "log_mixture_marginal": log_marginal,
    }

def exact_optional_stopping_false_exclusion(
    true_p: Fraction,
    delta: float,
    horizon: int,
) -> Fraction:
    """Exact DP probability that the CS excludes the fixed true p by horizon."""
    require(0 <= true_p <= 1 and horizon >= 1, "invalid exact DP parameters")
    limit = math.log(1.0 / delta)
    survivors = {0: Fraction(1)}
    rejected = Fraction(0)
    for n in range(1, horizon + 1):
        next_survivors: dict[int, Fraction] = {}
        for successes_so_far, mass in survivors.items():
            for outcome, probability in (
                (0, 1 - true_p),
                (1, true_p),
            ):
                if probability == 0:
                    continue
                successes = successes_so_far + outcome
                failures = n - successes
                path_mass = mass * probability
                if log_e_value(successes, failures, float(true_p)) >= limit:
                    rejected += path_mass
                else:
                    next_survivors[successes] = (
                        next_survivors.get(successes, Fraction(0)) + path_mass
                    )
        survivors = next_survivors
    return rejected

def weissman_binary_tv_radius(n: int, family_size: int = POLICY_FAMILY,
                              alpha: float = FAMILY_ALPHA) -> float:
    # Binary L1 has factor 2; TV confidence radius = sqrt(log(2*M/alpha)/(2n)).
    return min(1.0, math.nextafter(
        math.sqrt(math.log(2 * family_size / alpha) / (2.0 * n)) + 1e-12,
        math.inf,
    ))

def width_comparison() -> dict:
    p = 0.90
    outcomes = {}
    for n in (30, 100, 400, 1_000, 10_000):
        successes = round(n * p)
        failures = n - successes
        cs = bernoulli_confidence_sequence(
            successes, failures, FAMILY_ALPHA / POLICY_FAMILY
        )
        row_radius = weissman_binary_tv_radius(n)
        direct_lcb = cs["lower"]
        row_lcb = max(0.0, successes / n - row_radius)
        outcomes[str(n)] = {
            "successes": successes,
            "failures": failures,
            "direct_value_cs_lower": direct_lcb,
            "direct_value_cs_width": cs["upper"] - cs["lower"],
            "row_law_tv_lower": row_lcb,
            "row_law_tv_radius": row_radius,
        }
    return outcomes

def self_test() -> dict:
    delta = FAMILY_ALPHA / POLICY_FAMILY
    binary = exact_optional_stopping_false_exclusion(Fraction(1, 2), delta, 10)
    skewed = exact_optional_stopping_false_exclusion(Fraction(9, 10), delta, 10)
    require(float(binary) <= delta + 1e-12, "binary fixed-policy CS exceeded alpha")
    require(float(skewed) <= delta + 1e-12, "skewed fixed-policy CS exceeded alpha")

    interval = bernoulli_confidence_sequence(90, 10, delta)
    require(interval["lower"] <= 0.90 <= interval["upper"],
            "fixed-policy value CS does not contain fixture truth")
    require(0.0 < interval["lower"] < interval["upper"] < 1.0,
            "fixed-policy CS interval is degenerate")
    return {
        "status": "PASS",
        "binary_exact_false_exclusion_horizon_10": str(binary),
        "skewed_exact_false_exclusion_horizon_10": str(skewed),
        "policy_family_alpha": delta,
        "n100_p90_interval": [interval["lower"], interval["upper"]],
        "width_comparison": width_comparison(),
    }

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = self_test()
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")

if __name__ == "__main__":
    main()
