#!/usr/bin/env python3
"""Fixed-seed IID Monte Carlo comparison of simultaneous marginal coverage.

Compares two-sided Hoeffding and Clopper-Pearson intervals with the same
Bonferroni familywise correction over K source × state × outcome cells.
Four binary source/state strata are sampled independently in this reference
experiment; both complementary category intervals are checked. This is a
synthetic simulation, not evidence about any real calibration pipeline.
"""
from __future__ import annotations

import json
import math

import numpy as np
from scipy.stats import beta

SEED = 20261216
REPLICATES = 200_000
FAMILYWISE_ALPHA = 0.05
STRATA = 4
OUTCOMES = 2
K = STRATA * OUTCOMES
CELL_ALPHA = FAMILYWISE_ALPHA / K
SCENARIOS = {
    "balanced_moderate": ([0.10, 0.30, 0.60, 0.90], [40, 60, 100, 250]),
    "rare_and_near_certain": ([0.005, 0.02, 0.98, 0.995], [40, 60, 100, 250]),
    "small_unequal_strata": ([0.10, 0.25, 0.75, 0.90], [10, 20, 40, 60]),
    "heterogeneous_large_strata": ([0.03, 0.20, 0.70, 0.97], [100, 250, 500, 1000]),
}


def wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    z = 1.959963984540054
    proportion = successes / trials
    z2 = z * z
    denominator = 1.0 + z2 / trials
    center = (proportion + z2 / (2.0 * trials)) / denominator
    half = z * math.sqrt(
        proportion * (1.0 - proportion) / trials + z2 / (4.0 * trials * trials)
    ) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def clopper_pearson_lookup(sample_size: int) -> tuple[np.ndarray, np.ndarray]:
    counts = np.arange(sample_size + 1)
    lower = np.zeros(sample_size + 1, dtype=float)
    upper = np.ones(sample_size + 1, dtype=float)
    positive = counts > 0
    not_all = counts < sample_size
    lower[positive] = beta.ppf(
        CELL_ALPHA / 2.0,
        counts[positive],
        sample_size - counts[positive] + 1,
    )
    upper[not_all] = beta.ppf(
        1.0 - CELL_ALPHA / 2.0,
        counts[not_all] + 1,
        sample_size - counts[not_all],
    )
    return lower, upper


def evaluate_scenario(
    name: str,
    probabilities: list[float],
    sample_sizes: list[int],
    rng: np.random.Generator,
) -> dict:
    cp_covered = np.ones(REPLICATES, dtype=bool)
    hoeffding_covered = np.ones(REPLICATES, dtype=bool)
    diagnostics = []

    for stratum_index, (probability, sample_size) in enumerate(
        zip(probabilities, sample_sizes)
    ):
        counts = rng.binomial(sample_size, probability, size=REPLICATES)
        estimate = counts / float(sample_size)
        cp_lower, cp_upper = clopper_pearson_lookup(sample_size)
        cp_lower_one = cp_lower[counts]
        cp_upper_one = cp_upper[counts]
        failures = sample_size - counts
        cp_lower_zero = cp_lower[failures]
        cp_upper_zero = cp_upper[failures]
        cp_cell_covered = (
            (cp_lower_one <= probability)
            & (probability <= cp_upper_one)
            & (cp_lower_zero <= 1.0 - probability)
            & (1.0 - probability <= cp_upper_zero)
        )
        cp_covered &= cp_cell_covered

        radius = math.sqrt(
            math.log(2.0 * K / FAMILYWISE_ALPHA) / (2.0 * sample_size)
        )
        h_lower_one = np.maximum(0.0, estimate - radius)
        h_upper_one = np.minimum(1.0, estimate + radius)
        estimate_zero = 1.0 - estimate
        h_lower_zero = np.maximum(0.0, estimate_zero - radius)
        h_upper_zero = np.minimum(1.0, estimate_zero + radius)
        h_cell_covered = (
            (h_lower_one <= probability)
            & (probability <= h_upper_one)
            & (h_lower_zero <= 1.0 - probability)
            & (1.0 - probability <= h_upper_zero)
        )
        hoeffding_covered &= h_cell_covered

        diagnostics.append({
            "stratum_index": stratum_index,
            "true_probability_outcome_1": probability,
            "sample_size": sample_size,
            "cp_cell_and_complement_coverage": float(cp_cell_covered.mean()),
            "hoeffding_cell_and_complement_coverage": float(h_cell_covered.mean()),
        })

    cp_count = int(cp_covered.sum())
    h_count = int(hoeffding_covered.sum())
    cp_low, cp_high = wilson_interval(cp_count, REPLICATES)
    h_low, h_high = wilson_interval(h_count, REPLICATES)
    return {
        "scenario": name,
        "probabilities_by_stratum": probabilities,
        "sample_sizes_by_stratum": sample_sizes,
        "simultaneous_coverage": {
            "clopper_pearson_bonferroni": {
                "covered_replicates": cp_count,
                "replicates": REPLICATES,
                "estimate": cp_count / REPLICATES,
                "wilson_95_percent_monte_carlo_interval": [cp_low, cp_high],
            },
            "hoeffding_bonferroni": {
                "covered_replicates": h_count,
                "replicates": REPLICATES,
                "estimate": h_count / REPLICATES,
                "wilson_95_percent_monte_carlo_interval": [h_low, h_high],
            },
        },
        "stratum_marginal_coverage_diagnostics": diagnostics,
    }


def main() -> None:
    rng = np.random.default_rng(SEED)
    results = [
        evaluate_scenario(name, probabilities, sample_sizes, rng)
        for name, (probabilities, sample_sizes) in SCENARIOS.items()
    ]
    report = {
        "benchmark_id": "ORSE-SIMULTANEOUS-MARGINAL-COVERAGE-MC-V0",
        "status": "fixed-seed synthetic IID Monte Carlo; not real-world calibration evidence",
        "seed": SEED,
        "replicates_per_scenario": REPLICATES,
        "nominal_simultaneous_coverage": 1.0 - FAMILYWISE_ALPHA,
        "familywise_alpha": FAMILYWISE_ALPHA,
        "probability_cells_per_scenario": K,
        "simultaneous_scope": "4 source/state strata × 2 complementary binary outcome cells",
        "methods": {
            "clopper_pearson_bonferroni": "two-sided exact binomial equal-tail interval, per-cell alpha=alpha/K",
            "hoeffding_bonferroni": "two-sided Hoeffding radius sqrt(log(2K/alpha)/(2n)), per-cell alpha=alpha/K",
        },
        "sampling_assumptions": [
            "Within each stratum, observations are IID Bernoulli indicators for the specified outcome.",
            "Strata are generated independently in this Monte Carlo experiment; union-bound coverage guarantees do not require cross-stratum independence.",
            "Outcome 0 and outcome 1 counts are complementary; both corresponding intervals are explicitly included in the K=8 family.",
        ],
        "monte_carlo_uncertainty": "Wilson 95% intervals quantify finite simulation error only; they are not confidence intervals for an operational system.",
        "scenarios": results,
        "claim_ceiling": (
            "Simulation verifies behavior under the listed synthetic IID generators only. It does not validate actual sample independence, temporal mixing, adaptive selection, clustering, or data lineage. Coverage and width must be assessed separately."
        ),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
