#!/usr/bin/env python3
"""Exact repeated-epoch false-accept check for fixed-time vs alpha-spent TV bounds."""
from __future__ import annotations
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

DEFAULTS = {
    "outcome_count": 2,
    "candidate_row_family": 9,
    "samples_per_epoch": 50,
    "epochs": 100,
    "family_alpha": 0.05,
    "null_event_probability": 0.5,
}

def require(ok: bool, message: str) -> None:
    if not ok:
        raise AssertionError(message)

def tv_radius(n: int, k: int, family_size: int, alpha: float) -> float:
    require(n > 0 and k >= 2 and family_size > 0 and 0.0 < alpha < 1.0,
            "invalid confidence parameters")
    factor = (2 ** k) - 2
    return min(1.0, math.nextafter(
        math.sqrt(math.log(factor * family_size / alpha) / (2.0 * n)) + 1e-12,
        math.inf,
    ))

def anytime_alpha(alpha: float, epoch: int) -> float:
    require(epoch >= 1, "epoch numbers start at one")
    return alpha * 6.0 / (math.pi ** 2 * epoch ** 2)

def anytime_tv_radius(n: int, k: int, family_size: int, alpha: float, epoch: int) -> float:
    return tv_radius(n, k, family_size, anytime_alpha(alpha, epoch))

def one_epoch_false_accept_probability(
    n: int, true_probability: Fraction, radius: float
) -> Fraction:
    """Exact binomial chance that p_hat - radius exceeds the null threshold."""
    threshold = float(true_probability) + radius
    min_successes = math.floor(n * threshold) + 1
    if min_successes > n:
        return Fraction(0, 1)
    numerator = sum(math.comb(n, count) for count in range(min_successes, n + 1))
    return Fraction(numerator, 2 ** n)

def repeated_false_accept_probability(probabilities: list[Fraction]) -> Fraction:
    no_false_accept = Fraction(1, 1)
    for probability in probabilities:
        no_false_accept *= 1 - probability
    return 1 - no_false_accept

def run() -> dict:
    k = DEFAULTS["outcome_count"]
    family = DEFAULTS["candidate_row_family"]
    n = DEFAULTS["samples_per_epoch"]
    epochs = DEFAULTS["epochs"]
    alpha = DEFAULTS["family_alpha"]
    p0 = Fraction(1, 2)

    fixed_radius = tv_radius(n, k, family, alpha)
    fixed_epoch_probability = one_epoch_false_accept_probability(n, p0, fixed_radius)
    fixed_repeated = repeated_false_accept_probability([fixed_epoch_probability] * epochs)

    spent = [anytime_alpha(alpha, epoch) for epoch in range(1, epochs + 1)]
    anytime_radii = [
        anytime_tv_radius(n, k, family, alpha, epoch)
        for epoch in range(1, epochs + 1)
    ]
    anytime_epoch_probabilities = [
        one_epoch_false_accept_probability(n, p0, radius)
        for radius in anytime_radii
    ]
    anytime_repeated = repeated_false_accept_probability(anytime_epoch_probabilities)

    require(sum(spent) < alpha, "finite alpha-spending sum must remain below family alpha")
    require(float(fixed_repeated) > float(anytime_repeated),
            "alpha spending should reduce repeated false-accept probability")
    require(float(anytime_repeated) <= alpha,
            "anytime false-accept probability exceeded family alpha")

    # The infinite sum is exactly alpha because sum(1/t^2) = pi^2/6.
    return {
        "experiment": "repeated_calibration_epoch_alpha_spending.v1",
        "status": "PASS",
        **DEFAULTS,
        "fixed_time": {
            "tv_radius_per_epoch": fixed_radius,
            "exact_false_accept_probability_per_epoch": str(fixed_epoch_probability),
            "false_accept_probability_over_all_epochs": float(fixed_repeated),
            "false_accept_fraction_over_all_epochs": str(fixed_repeated),
        },
        "alpha_spent_time_uniform": {
            "alpha_spending": "alpha_t = alpha * 6 / (pi^2 * t^2)",
            "sum_alpha_over_observed_epochs": sum(spent),
            "infinite_sum_alpha": alpha,
            "tv_radius_first_epoch": anytime_radii[0],
            "tv_radius_last_epoch": anytime_radii[-1],
            "exact_false_accept_probability_over_all_epochs": str(anytime_repeated),
            "false_accept_probability_over_all_epochs": float(anytime_repeated),
        },
        "comparison": {
            "relative_false_accept_reduction": (
                1.0 - float(anytime_repeated) / float(fixed_repeated)
            ),
            "interpretation": "Repeatedly applying a fresh fixed-time 1-alpha test does not give a 1-alpha guarantee over epochs. Spending alpha across epochs controls the entire calibration sequence.",
        },
        "scope": {
            "sampling": "each epoch uses a fresh independent validation cohort",
            "null": "true event probability equals the required decision threshold",
            "metric": "one-sided event error is bounded by the categorical TV radius",
            "not_claimed": [
                "This alpha-spending union-bound baseline is not a new confidence-sequence theorem.",
                "It is not as sample-efficient as dedicated MDP or betting/test-martingale confidence sequences.",
                "It does not protect against unobserved within-epoch drift or invalid sampling assumptions.",
            ],
        },
    }

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = run()
    output = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output, encoding="utf-8")
    print(output, end="")

if __name__ == "__main__":
    main()
