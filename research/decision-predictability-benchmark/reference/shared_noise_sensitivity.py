#!/usr/bin/env python3
"""Exact shared-noise sensitivity sweep for conditional versus naive fusion."""
from __future__ import annotations

from math import isclose


def _posterior(prior_a: float, likelihood_a: float, prior_b: float, likelihood_b: float) -> float:
    weight_a = prior_a * likelihood_a
    weight_b = prior_b * likelihood_b
    return weight_a / (weight_a + weight_b)


def evaluate_correlation(rho: float) -> dict[str, float]:
    """Two Bernoulli channels coupled by a shared disturbance parameter.

    First-channel positive rates are 0.8 under A and 0.2 under B.
    The second-channel marginal rates are 0.65 under A and 0.35 under B.
    rho controls dependence while preserving those second-channel marginals:
      q(+ | h, first=+) = p2(h) + rho * (1 - p1(h))
      q(+ | h, first=-) = p2(h) - rho * p1(h)
    """
    if not 0.0 <= rho <= 0.8125:
        raise ValueError("rho must be within the probability-valid interval [0, 0.8125]")

    p1_a, p1_b = 0.8, 0.2
    p2_a, p2_b = 0.65, 0.35

    q_a_given_first_positive = p2_a + rho * (1.0 - p1_a)
    q_b_given_first_positive = p2_b + rho * (1.0 - p1_b)
    q_a_given_first_negative = p2_a - rho * p1_a
    q_b_given_first_negative = p2_b - rho * p1_b

    conditional_a = _posterior(0.5, p1_a * q_a_given_first_positive,
                               0.5, p1_b * q_b_given_first_positive)

    # The second-channel marginals remain p2_a and p2_b by construction.
    naive_independence_a = _posterior(0.5, p1_a * p2_a,
                                      0.5, p1_b * p2_b)

    # Verify that the dependence parameter has not changed either marginal.
    reconstructed_p2_a = (
        p1_a * q_a_given_first_positive
        + (1.0 - p1_a) * q_a_given_first_negative
    )
    reconstructed_p2_b = (
        p1_b * q_b_given_first_positive
        + (1.0 - p1_b) * q_b_given_first_negative
    )
    assert isclose(reconstructed_p2_a, p2_a, abs_tol=1e-12)
    assert isclose(reconstructed_p2_b, p2_b, abs_tol=1e-12)

    return {
        "rho": rho,
        "conditional_posterior_A": conditional_a,
        "naive_independence_posterior_A": naive_independence_a,
        "overconfidence_delta": naive_independence_a - conditional_a,
        "p_sensor2_positive_given_A_sensor1_positive": q_a_given_first_positive,
        "p_sensor2_positive_given_B_sensor1_positive": q_b_given_first_positive,
    }


def run() -> dict:
    rows = [evaluate_correlation(rho) for rho in (0.0, 0.25, 0.5, 0.7)]
    assert isclose(rows[0]["conditional_posterior_A"],
                   rows[0]["naive_independence_posterior_A"], abs_tol=1e-12)
    assert isclose(rows[2]["conditional_posterior_A"], 0.8, abs_tol=1e-12)
    assert rows[2]["overconfidence_delta"] > 0.08
    assert rows[3]["overconfidence_delta"] > 0.10
    return {
        "fixture": "shared-noise-conditional-sensitivity-v1",
        "first_channel_positive_rates": {"A": 0.8, "B": 0.2},
        "second_channel_marginal_positive_rates": {"A": 0.65, "B": 0.35},
        "sweep": rows,
        "claim_boundary": (
            "Exact binary synthetic likelihood construction only; "
            "not a learned dependence model or live calibration result."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=2, sort_keys=True))
