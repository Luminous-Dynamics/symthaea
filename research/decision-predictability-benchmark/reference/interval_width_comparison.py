#!/usr/bin/env python3
"""Compare simultaneous Hoeffding and Bonferroni-Clopper-Pearson interval widths.

This is a deterministic width-profile comparison, not a coverage simulation.
It uses a fixed grid of empirical proportions and SciPy's beta quantiles.
Both procedures use a two-sided per-cell error level alpha/K, so a union bound
provides simultaneous coverage at least 1-alpha under the relevant sampling
conditions. The purpose is to expose the conservatism of Hoeffding's simple
distribution-free radius and motivate a more efficient qualified method.
"""
from __future__ import annotations

import json
import math

from scipy.stats import beta, chi2

ALPHA = 0.05
CELL_COUNTS = (8, 32, 128)
SAMPLE_SIZES = (40, 60, 100, 250, 500, 1000)
EMPIRICAL_PROPORTIONS = (
    0.0,
    0.01,
    0.05,
    0.10,
    0.25,
    0.50,
    0.75,
    0.90,
    0.95,
    0.99,
    1.0,
)


def clopper_pearson_interval(
    observed_count: int, sample_size: int, cell_alpha: float
) -> tuple[float, float]:
    """Two-sided exact binomial interval at cell_alpha."""
    if observed_count == 0:
        lower = 0.0
    else:
        lower = float(
            beta.ppf(
                cell_alpha / 2.0,
                observed_count,
                sample_size - observed_count + 1,
            )
        )
    if observed_count == sample_size:
        upper = 1.0
    else:
        upper = float(
            beta.ppf(
                1.0 - cell_alpha / 2.0,
                observed_count + 1,
                sample_size - observed_count,
            )
        )
    return lower, upper


def row_for(cell_count: int, sample_size: int) -> dict[str, float | int]:
    cell_alpha = ALPHA / cell_count
    hoeffding_radius = math.sqrt(
        math.log(2.0 * cell_count / ALPHA) / (2.0 * sample_size)
    )
    cp_half_widths: list[float] = []
    goodman_half_widths: list[float] = []
    goodman_chi_square = float(chi2.isf(cell_alpha, df=1))
    for empirical_p in EMPIRICAL_PROPORTIONS:
        observed = min(
            sample_size,
            max(0, int(math.floor(empirical_p * sample_size + 0.5))),
        )
        lower, upper = clopper_pearson_interval(
            observed, sample_size, cell_alpha
        )
        cp_half_widths.append((upper - lower) / 2.0)
        goodman_root = math.sqrt(
            goodman_chi_square
            * (
                goodman_chi_square
                + 4.0 * observed * (sample_size - observed) / sample_size
            )
        )
        goodman_denominator = 2.0 * (sample_size + goodman_chi_square)
        goodman_lower = max(
            0.0,
            (goodman_chi_square + 2.0 * observed - goodman_root)
            / goodman_denominator,
        )
        goodman_upper = min(
            1.0,
            (goodman_chi_square + 2.0 * observed + goodman_root)
            / goodman_denominator,
        )
        goodman_half_widths.append((goodman_upper - goodman_lower) / 2.0)

    cp_mean = sum(cp_half_widths) / len(cp_half_widths)
    goodman_mean = sum(goodman_half_widths) / len(goodman_half_widths)
    cp_max = max(cp_half_widths)
    cp_median = sorted(cp_half_widths)[len(cp_half_widths) // 2]
    goodman_max = max(goodman_half_widths)
    goodman_median = sorted(goodman_half_widths)[len(goodman_half_widths) // 2]
    return {
        "probability_cells": cell_count,
        "sample_size_per_stratum": sample_size,
        "familywise_alpha": ALPHA,
        "per_cell_alpha_bonferroni": cell_alpha,
        "hoeffding_half_width": hoeffding_radius,
        "clopper_pearson_mean_half_width_on_grid": cp_mean,
        "clopper_pearson_median_half_width_on_grid": cp_median,
        "clopper_pearson_max_half_width_on_grid": cp_max,
        "goodman_mean_half_width_on_grid": goodman_mean,
        "goodman_median_half_width_on_grid": goodman_median,
        "goodman_max_half_width_on_grid": goodman_max,
        "goodman_chi_square_quantile": goodman_chi_square,
        "goodman_mean_to_hoeffding_ratio": goodman_mean / hoeffding_radius,
        "goodman_max_to_hoeffding_ratio": goodman_max / hoeffding_radius,
        "cp_mean_to_hoeffding_ratio": cp_mean / hoeffding_radius,
        "cp_max_to_hoeffding_ratio": cp_max / hoeffding_radius,
    }


def main() -> None:
    rows = [
        row_for(cell_count, sample_size)
        for cell_count in CELL_COUNTS
        for sample_size in SAMPLE_SIZES
    ]
    report = {
        "benchmark_id": "ORSE-HOEFFDING-GOODMAN-CP-WIDTH-PROFILE-V1",
        "status": "deterministic interval-width profile; not a coverage simulation",
        "assumptions": [
            "Within each calibration stratum, observations are IID Bernoulli indicators for a given outcome cell.",
            "Bonferroni union bound across all declared source-state-outcome probability cells.",
            "No independence between cells or strata is required for the union bound.",
            "Empirical proportions are a fixed design grid, not sampled data.",
        ],
        "alpha": ALPHA,
        "empirical_proportion_grid": EMPIRICAL_PROPORTIONS,
        "probability_cell_counts": CELL_COUNTS,
        "sample_sizes": SAMPLE_SIZES,
        "rows": rows,
        "interpretation": (
            "Goodman Wilson-score, Clopper-Pearson and Hoeffding + Bonferroni widths are compared. "
            "Goodman's asymptotic construction must be checked against coverage. "
            "This width grid does not measure realized coverage or validate any "
            "sampling design. Compare coverage separately with preregistered "
            "Monte Carlo and held-out calibration experiments."
        ),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
