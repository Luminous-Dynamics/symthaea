"""Paired cluster-level bootstrap for perturbation benchmark comparisons.

Each row is one independent biological evaluation unit (for example, donor or
biological replicate after within-unit aggregation). Genes/cells within an
experimental unit must not be passed as independent bootstrap rows.
"""
from __future__ import annotations
from collections.abc import Sequence
from typing import Any
import numpy as np


def paired_cluster_bootstrap(
    unit_ids: Sequence[str],
    candidate_scores: Any,
    comparator_scores: Any,
    *,
    n_resamples: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 20261217,
) -> dict[str, Any]:
    """Estimate paired mean score difference and percentile bootstrap interval.

    Inputs contain one candidate and comparator summary score per independent
    unit. Positive difference means candidate > comparator. For lower-is-better
    error metrics, negate scores first and document that transformation.

    The bootstrap probability that candidate > comparator is descriptive, not
    a frequentist p-value or substitute for a preregistered inferential design.
    """
    ids = list(unit_ids)
    candidate = np.asarray(candidate_scores, dtype=float)
    comparator = np.asarray(comparator_scores, dtype=float)
    if candidate.ndim != 1 or comparator.ndim != 1:
        raise ValueError("candidate_scores and comparator_scores must be one-dimensional")
    if candidate.size < 2 or comparator.size < 2:
        raise ValueError("at least two independent evaluation units are required")
    if candidate.shape != comparator.shape:
        raise ValueError("candidate_scores and comparator_scores must have identical shape")
    if len(ids) != candidate.size:
        raise ValueError("unit_ids must contain exactly one ID per score pair")
    if any(not isinstance(item, str) or not item.strip() for item in ids):
        raise ValueError("unit_ids must be non-empty strings")
    if len(set(ids)) != len(ids):
        raise ValueError("unit_ids must be unique; aggregate within each biological unit first")
    if not np.isfinite(candidate).all() or not np.isfinite(comparator).all():
        raise ValueError("scores must be finite")
    if not isinstance(n_resamples, int) or n_resamples < 100:
        raise ValueError("n_resamples must be an integer >= 100")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must lie strictly between 0 and 1")
    if not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    differences = candidate - comparator
    observed = float(np.mean(differences))
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, differences.size, size=(n_resamples, differences.size))
    bootstrap_means = np.mean(differences[indices], axis=1)
    tail = (1.0 - confidence_level) / 2.0
    lower, upper = np.quantile(bootstrap_means, [tail, 1.0 - tail])
    return {
        "n_independent_units": int(differences.size),
        "unit_ids": ids,
        "candidate_mean": float(np.mean(candidate)),
        "comparator_mean": float(np.mean(comparator)),
        "mean_paired_difference": observed,
        "confidence_level": float(confidence_level),
        "percentile_interval": [float(lower), float(upper)],
        "bootstrap_probability_candidate_better": float(np.mean(bootstrap_means > 0.0)),
        "bootstrap_resamples": n_resamples,
        "seed": seed,
        "interpretation": (
            "Paired bootstrap over independent evaluation units. The probability is descriptive, not a p-value. "
            "Unit scores must be aggregated before resampling; genes/cells are not independent units."
        ),
    }
