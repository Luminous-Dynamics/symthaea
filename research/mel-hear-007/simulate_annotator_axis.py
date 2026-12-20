#!/usr/bin/env python3
"""Synthetic calibration study for work × performer × annotator dependence.

This is research code, not a production estimator. The response is a paired
candidate-minus-baseline annotation-relative concordance difference in
{-1, 0, +1}. It is not a measure of latent musical truth.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

# Frozen Student-t 97.5th percentiles for df=min(24, 12, A)-1, A in {4,8,16}.
# These constants avoid introducing a second numerical dependency.
T_CRITICAL_975 = {
    3: 3.182446305284263,
    7: 2.3646242510102993,
    11: 2.200985160082949,
}
METHODS = (
    "iid_normal_naive",
    "work_only_percentile",
    "work_performer_percentile",
    "work_performer_annotator_percentile",
    "work_performer_annotator_t_reference",
)


def expected_delta(mu: float, sw: float, sp: float, sa: float,
                   se: float, cutoff: float) -> float:
    """Population E[D] for the thresholded normal random-effects DGP."""
    sd = math.sqrt(sw * sw + sp * sp + sa * sa + se * se)
    normal = NormalDist(mu, sd)
    return (1.0 - normal.cdf(cutoff)) - normal.cdf(-cutoff)


def bootstrap_axis_counts(rng: np.random.Generator, replicates: int,
                          levels: int) -> np.ndarray:
    """Return multinomial bootstrap multiplicities for one crossed axis."""
    draws = rng.integers(0, levels, size=(replicates, levels))
    counts = np.zeros((replicates, levels), dtype=np.float64)
    rows = np.repeat(np.arange(replicates), levels)
    np.add.at(counts, (rows, draws.reshape(-1)), 1.0)
    return counts


def multiway_pigeonhole_means(cube: np.ndarray, work_counts: np.ndarray,
                              performer_counts: np.ndarray,
                              annotator_counts: np.ndarray) -> np.ndarray:
    """Three-way pigeonhole means; axis multiplicities multiply."""
    weighted_work = np.einsum(
        "bw,wpa->bpa", work_counts, cube, optimize=True
    )
    weighted_performer = np.einsum(
        "bp,bpa->ba", performer_counts, weighted_work, optimize=True
    )
    weighted_total = np.einsum(
        "ba,ba->b", annotator_counts, weighted_performer, optimize=True
    )
    denominator = cube.shape[0] * cube.shape[1] * cube.shape[2]
    return weighted_total / denominator


def draw_panel(rng: np.random.Generator, annotators: int, mu: float,
               works: int = 24, performers: int = 12,
               sigma_work: float = 0.45, sigma_performer: float = 0.55,
               sigma_annotator: float = 0.75,
               sigma_residual: float = 0.8,
               cutoff: float = 0.55) -> np.ndarray:
    """Draw paired concordance differences with three crossed random effects."""
    work_effect = rng.normal(0.0, sigma_work, works)
    performer_effect = rng.normal(0.0, sigma_performer, performers)
    annotator_effect = rng.normal(0.0, sigma_annotator, annotators)
    residual = rng.normal(0.0, sigma_residual,
                          (works, performers, annotators))
    latent = (
        mu
        + work_effect[:, None, None]
        + performer_effect[None, :, None]
        + annotator_effect[None, None, :]
        + residual
    )
    return np.where(latent > cutoff, 1.0,
                    np.where(latent < -cutoff, -1.0, 0.0))


def simulate_design(annotators: int, mu: float, replications: int,
                    bootstrap_replicates: int, seed: int,
                    works: int = 24, performers: int = 12,
                    sigma_work: float = 0.45,
                    sigma_performer: float = 0.55,
                    sigma_annotator: float = 0.75,
                    sigma_residual: float = 0.8,
                    cutoff: float = 0.55) -> dict:
    """Compare naive and crossed-axis intervals against the known DGP mean."""
    rng = np.random.default_rng(seed)
    truth = expected_delta(
        mu, sigma_work, sigma_performer, sigma_annotator,
        sigma_residual, cutoff
    )
    df = min(works, performers, annotators) - 1
    t_critical = T_CRITICAL_975[df]
    hits = np.zeros(len(METHODS), dtype=np.float64)
    widths = np.zeros(len(METHODS), dtype=np.float64)

    ones_performers = np.ones((bootstrap_replicates, performers))
    ones_annotators = np.ones((bootstrap_replicates, annotators))

    for _ in range(replications):
        panel = draw_panel(
            rng, annotators, mu, works, performers, sigma_work,
            sigma_performer, sigma_annotator, sigma_residual, cutoff
        )
        observed = float(panel.mean())

        work_counts = bootstrap_axis_counts(
            rng, bootstrap_replicates, works
        )
        performer_counts = bootstrap_axis_counts(
            rng, bootstrap_replicates, performers
        )
        annotator_counts = bootstrap_axis_counts(
            rng, bootstrap_replicates, annotators
        )

        work_only = multiway_pigeonhole_means(
            panel, work_counts, ones_performers, ones_annotators
        )
        work_performer = multiway_pigeonhole_means(
            panel, work_counts, performer_counts, ones_annotators
        )
        three_way = multiway_pigeonhole_means(
            panel, work_counts, performer_counts, annotator_counts
        )

        naive_se = float(panel.std(ddof=1) / math.sqrt(panel.size))
        intervals = (
            (observed - 1.96 * naive_se, observed + 1.96 * naive_se),
            tuple(np.quantile(work_only, [0.025, 0.975])),
            tuple(np.quantile(work_performer, [0.025, 0.975])),
            tuple(np.quantile(three_way, [0.025, 0.975])),
            (
                observed - t_critical * float(three_way.std(ddof=1)),
                observed + t_critical * float(three_way.std(ddof=1)),
            ),
        )
        for index, (lower, upper) in enumerate(intervals):
            hits[index] += lower <= truth <= upper
            widths[index] += upper - lower

    coverage = hits / replications
    mean_width = widths / replications
    return {
        "annotators": annotators,
        "mu": mu,
        "population_expected_delta": round(truth, 8),
        "replications": replications,
        "bootstrap_replicates": bootstrap_replicates,
        "t_reference_df": df,
        "t_reference_critical_975": round(t_critical, 8),
        "methods": [
            {
                "method": method,
                "coverage": round(float(value), 4),
                "coverage_mcse": round(
                    float(math.sqrt(value * (1.0 - value) / replications)), 4
                ),
                "mean_interval_width": round(float(width), 4),
            }
            for method, value, width in zip(METHODS, coverage, mean_width)
        ],
    }


def build_report(replications: int = 400, bootstrap_replicates: int = 199,
                 seed: int = 20261220) -> dict:
    """Build retained null and positive-shift Monte Carlo conditions."""
    results = []
    for scenario, mu in (("null", 0.0), ("positive_shift", 0.12)):
        for index, annotators in enumerate((4, 8, 16)):
            result = simulate_design(
                annotators=annotators,
                mu=mu,
                replications=replications,
                bootstrap_replicates=bootstrap_replicates,
                seed=seed + index * 1000 + (10000 if mu else 0),
            )
            result["scenario"] = scenario
            results.append(result)

    return {
        "schema_version": "mel-hear-007-annotator-axis-simulation-v0",
        "protocol": {
            "seed": seed,
            "work_clusters": 24,
            "performer_clusters": 12,
            "annotator_clusters": [4, 8, 16],
            "replications_per_condition": replications,
            "bootstrap_replicates": bootstrap_replicates,
            "nominal_confidence": 0.95,
            "response": (
                "D=+1 when latent candidate advantage exceeds +cutoff; "
                "D=-1 when below -cutoff; otherwise D=0. Additive normal "
                "work, performer, annotator and within-cell effects."
            ),
            "estimand": (
                "Population-expected paired annotation-relative concordance "
                "difference for candidate minus baseline, averaged over new "
                "source works, performers and qualified annotators. This is "
                "not latent musical truth, label validity or human-level "
                "capability."
            ),
            "intervals": {
                "iid_normal_naive": (
                    "Normal interval using individual-rating standard error; "
                    "deliberately ignores repeated-factor dependence."
                ),
                "work_only_percentile": (
                    "Resamples works; holds performer and annotator identities "
                    "fixed."
                ),
                "work_performer_percentile": (
                    "Two-way pigeonhole bootstrap over works and performers; "
                    "holds annotators fixed."
                ),
                "work_performer_annotator_percentile": (
                    "Three-way pigeonhole bootstrap over works, performers "
                    "and annotators; axis multiplicities multiply."
                ),
                "work_performer_annotator_t_reference": (
                    "Research-only symmetric interval using the three-way "
                    "bootstrap SD and Student-t critical value with "
                    "df=min(G_work,G_performer,G_annotator)-1. Not CR2, not a "
                    "general multiway cluster-robust variance estimator, and "
                    "not a wild-cluster bootstrap."
                ),
            },
        },
        "results": results,
        "claim_limits": [
            "Synthetic Gaussian random-effects calibration only; no real human annotations or model predictions.",
            "Balanced complete crossed panel only; no missingness, unbalanced cells, nested sessions, ensemble membership or informative sampling.",
            "Paired annotation-relative concordance measures agreement with sampled raters, not correctness against universal musical truth.",
            "A rater-disjoint holdout remains necessary to protect evaluation from rubric/model-development leakage.",
            "No method is selected for production from this simulation alone.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replications", type=int, default=400)
    parser.add_argument("--bootstrap-replicates", type=int, default=199)
    parser.add_argument("--seed", type=int, default=20261220)
    args = parser.parse_args()

    report = build_report(
        replications=args.replications,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
