"""Positive/negative-control calibration metrics for perturbation benchmarks.

Implements the dynamic-range-fraction (DRF) definition from Miller et al.
(Nature Biotechnology, 2026). The caller supplies metric scores for a negative
control, positive control and theoretical perfect score. This module does not
construct the biological controls.
"""
from __future__ import annotations
from typing import Any, Literal
import numpy as np

Direction = Literal["higher", "lower"]


def dynamic_range_fraction(
    negative_control_score: Any,
    positive_control_score: Any,
    perfect_score: Any,
    *,
    direction: Direction,
    epsilon: float = 1e-6,
) -> float | np.ndarray:
    """Calculate DRF; scores may be scalars or broadcast-compatible arrays.

    Higher-is-better: (positive - negative) / (perfect - negative + epsilon).
    Lower-is-better: (negative - positive) / (negative - perfect + epsilon).
    Values are not clipped. Negative values mean the positive control performs
    worse than the negative control; values above one are retained.
    """
    if direction not in ("higher", "lower"):
        raise ValueError("direction must be 'higher' or 'lower'")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    negative = np.asarray(negative_control_score, dtype=float)
    positive = np.asarray(positive_control_score, dtype=float)
    perfect = np.asarray(perfect_score, dtype=float)
    if not (np.isfinite(negative).all() and np.isfinite(positive).all() and np.isfinite(perfect).all()):
        raise ValueError("control and perfect scores must be finite")
    try:
        negative, positive, perfect = np.broadcast_arrays(negative, positive, perfect)
    except ValueError as exc:
        raise ValueError("control and perfect score shapes are not broadcast-compatible") from exc
    if direction == "higher":
        denominator, numerator = perfect - negative + epsilon, positive - negative
    else:
        denominator, numerator = negative - perfect + epsilon, negative - positive
    if np.any(denominator <= epsilon * 0.5):
        raise ValueError("perfect score must be strictly better than the negative control")
    result = numerator / denominator
    return float(result) if result.ndim == 0 else result
