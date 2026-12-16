#!/usr/bin/env python3
"""Fixed-seed IID Monte Carlo comparison of simultaneous marginal coverage.

Compares two-sided Hoeffding and Clopper-Pearson intervals with the same
Bonferroni familywise correction over K source × state × outcome probability
cells. It includes binary and ternary multinomial source/state strata. This is
a synthetic simulation, not evidence about any real calibration pipeline.
"""
from __future__ import annotations

import json
import math

import numpy as np
from scipy.stats import beta, chi2

SEED = 20261216
REPLICATES = 200_000
FAMILYWISE_ALPHA = 0.05
SCENARIOS = {
    "balanced_binary": (
        [[0.90, 0.10], [0.70, 0.30], [0.40, 0.60], [0.10, 0.90]],
        [40, 60, 100, 250],
    ),
    "rare_binary": (
        [[0.995, 0.005], [0.98, 0.02], [0.02, 0.98], [0.005, 0.995]],
        [40, 60, 100, 250],
    ),
    "small_unequal_binary": (
        [[0.90, 0.10], [0.75, 0.25], [0.25, 0.75], [0.10, 0.90]],
        [10, 20, 40, 60],
    ),
    "heterogeneous_large_binary": (
        [[0.97, 0.03], [0.80, 0.20], [0.30, 0.70], [0.03, 0.97]],
        [100, 250, 500, 1000],
    ),
    "balanced_ternary": (
        [[0.20, 0.30, 0.50], [0.10, 0.70, 0.20], [0.60, 0.30, 0.10], [0.25, 0.25, 0.50]],
        [40, 60, 100, 250],
    ),
    "rare_ternary": (
        [[0.005, 0.045, 0.95], [0.01, 0.19, 0.80], [0.80, 0.199, 0.001], [0.33, 0.33, 0.34]],
        [40, 60, 100, 250],
    ),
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


def clopper_pearson_lookup(sample_size: int, cell_alpha: float) -> tuple[np.ndarray, np.ndarray]:
    counts = np.arange(sample_size + 1)
    lower = np.zeros(sample_size + 1, dtype=float)
    upper = np.ones(sample_size + 1, dtype=float)
    positive = counts > 0
    not_all = counts < sample_size
    lower[positive] = beta.ppf(
        cell_alpha / 2.0,
        counts[positive],
        sample_size - counts[positive] + 1,
    )
    upper[not_all] = beta.ppf(
        1.0 - cell_alpha / 2.0,
        counts[not_all] + 1,
        sample_size - counts[not_all],
    )
    return lower, upper


def evaluate_scenario(
    name: str,
    probabilities_by_stratum: list[list[float]],
    sample_sizes: list[int],
    rng: np.random.Generator,
) -> dict:
    cell_count = sum(len(probabilities) for probabilities in probabilities_by_stratum)
    cell_alpha = FAMILYWISE_ALPHA / cell_count
    cp_covered = np.ones(REPLICATES, dtype=bool)
    hoeffding_covered = np.ones(REPLICATES, dtype=bool)
    goodman_covered = np.ones(REPLICATES, dtype=bool)
    goodman_chi_square = float(chi2.isf(cell_alpha, df=1))
    diagnostics = []

    for stratum_index, (probabilities, sample_size) in enumerate(
        zip(probabilities_by_stratum, sample_sizes)
    ):
        probability_vector = np.asarray(probabilities, dtype=float)
        if np.any(probability_vector <= 0.0) or not np.isclose(probability_vector.sum(), 1.0):
            raise ValueError(f"invalid multinomial probabilities in {name}/{stratum_index}")

        # Preserve the previous binary RNG stream exactly; use multinomial
        # sampling for three-or-more-category strata.
        if len(probabilities) == 2:
            successes = rng.binomial(sample_size, float(probability_vector[1]), size=REPLICATES)
            counts = np.column_stack((sample_size - successes, successes))
        else:
            counts = rng.multinomial(sample_size, probability_vector, size=REPLICATES)

        cp_lower, cp_upper = clopper_pearson_lookup(sample_size, cell_alpha)
        radius = math.sqrt(
            math.log(2.0 * cell_count / FAMILYWISE_ALPHA) / (2.0 * sample_size)
        )
        stratum_cp_covered = np.ones(REPLICATES, dtype=bool)
        stratum_hoeffding_covered = np.ones(REPLICATES, dtype=bool)
        stratum_goodman_covered = np.ones(REPLICATES, dtype=bool)

        for outcome_index, true_probability in enumerate(probability_vector):
            observed = counts[:, outcome_index]
            cp_cell_covered = (
                (cp_lower[observed] <= true_probability)
                & (true_probability <= cp_upper[observed])
            )
            estimate = observed / float(sample_size)
            h_lower = np.maximum(0.0, estimate - radius)
            h_upper = np.minimum(1.0, estimate + radius)
            h_cell_covered = (h_lower <= true_probability) & (true_probability <= h_upper)
            goodman_root = np.sqrt(
                goodman_chi_square
                * (
                    goodman_chi_square
                    + 4.0 * observed * (sample_size - observed) / float(sample_size)
                )
            )
            goodman_denominator = 2.0 * (sample_size + goodman_chi_square)
            goodman_lower = np.maximum(
                0.0, (goodman_chi_square + 2.0 * observed - goodman_root)
                / goodman_denominator
            )
            goodman_upper = np.minimum(
                1.0, (goodman_chi_square + 2.0 * observed + goodman_root)
                / goodman_denominator
            )
            goodman_cell_covered = (
                (goodman_lower <= true_probability)
                & (true_probability <= goodman_upper)
            )
            stratum_cp_covered &= cp_cell_covered
            stratum_hoeffding_covered &= h_cell_covered
            stratum_goodman_covered &= goodman_cell_covered

        cp_covered &= stratum_cp_covered
        hoeffding_covered &= stratum_hoeffding_covered
        goodman_covered &= stratum_goodman_covered
        diagnostics.append({
            "stratum_index": stratum_index,
            "true_probabilities": probabilities,
            "sample_size": sample_size,
            "cp_all_categories_coverage": float(stratum_cp_covered.mean()),
            "hoeffding_all_categories_coverage": float(stratum_hoeffding_covered.mean()),
            "goodman_all_categories_coverage": float(stratum_goodman_covered.mean()),
        })

    cp_count = int(cp_covered.sum())
    h_count = int(hoeffding_covered.sum())
    goodman_count = int(goodman_covered.sum())
    cp_low, cp_high = wilson_interval(cp_count, REPLICATES)
    h_low, h_high = wilson_interval(h_count, REPLICATES)
    goodman_low, goodman_high = wilson_interval(goodman_count, REPLICATES)
    return {
        "scenario": name,
        "category_count_by_stratum": [len(p) for p in probabilities_by_stratum],
        "probabilities_by_stratum": probabilities_by_stratum,
        "sample_sizes_by_stratum": sample_sizes,
        "probability_cell_count": cell_count,
        "per_cell_alpha_bonferroni": cell_alpha,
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
            "goodman_bonferroni": {
                "covered_replicates": goodman_count,
                "replicates": REPLICATES,
                "estimate": goodman_count / REPLICATES,
                "wilson_95_percent_monte_carlo_interval": [goodman_low, goodman_high],
                "chi_square_quantile": goodman_chi_square,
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
        "benchmark_id": "ORSE-SIMULTANEOUS-MARGINAL-COVERAGE-MC-V1",
        "status": "fixed-seed synthetic IID Monte Carlo; not real-world calibration evidence",
        "seed": SEED,
        "replicates_per_scenario": REPLICATES,
        "nominal_simultaneous_coverage": 1.0 - FAMILYWISE_ALPHA,
        "familywise_alpha": FAMILYWISE_ALPHA,
        "methods": {
            "clopper_pearson_bonferroni": "two-sided exact binomial equal-tail interval, per-cell alpha=alpha/K",
            "hoeffding_bonferroni": "two-sided Hoeffding radius sqrt(log(2K/alpha)/(2n)), per-cell alpha=alpha/K",
            "goodman_bonferroni": "Goodman (1965) Wilson score-type interval using chi-square(1) quantile at 1-alpha/K; asymptotic candidate",
        },
        "sampling_assumptions": [
            "Within each source/state stratum, observations are IID categorical draws from the declared multinomial probability vector.",
            "Strata are generated independently in this Monte Carlo experiment; union-bound coverage guarantees do not require cross-stratum independence.",
            "K is recomputed as the sum of outcome categories across all source/state strata.",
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
