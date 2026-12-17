"""Perturbation-aware, no-op-relative metrics for biological response models.

Inputs are aligned arrays. This module does not normalize single-cell data,
infer differential expression, or choose a biological neutral zone. Neutral
thresholds must come from control-only pseudo-perturbations or be preregistered.
"""
from __future__ import annotations

from typing import Any
import numpy as np

CLASS_NAMES = {-1: "negative", 0: "neutral", 1: "positive"}


def _vector(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional per-gene vector")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    return arr


def _matrix(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional cells-by-genes matrix")
    if arr.shape[0] < 2 or arr.shape[1] == 0:
        raise ValueError(f"{name} needs at least two cells and one gene")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    return arr


def estimate_neutral_thresholds(
    control_null_deltas: Any,
    *,
    quantile: float = 0.95,
    absolute_floor: float = 0.0,
) -> np.ndarray:
    """Estimate per-gene neutral bands from control-vs-control pseudo-effects.

    control_null_deltas has shape (n_null_contrasts, n_genes) and must contain
    deltas generated exclusively from control samples, ideally by splitting
    biological control replicates. Do not use held-out perturbed outcomes.
    """
    values = np.asarray(control_null_deltas, dtype=float)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] == 0:
        raise ValueError("control_null_deltas must have shape (at least 2 contrasts, genes)")
    if not np.isfinite(values).all():
        raise ValueError("control_null_deltas contains NaN or infinite values")
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must lie strictly between 0 and 1")
    if not np.isfinite(absolute_floor) or absolute_floor < 0.0:
        raise ValueError("absolute_floor must be finite and non-negative")
    return np.maximum(np.quantile(np.abs(values), quantile, axis=0), absolute_floor)


def classify_effects(deltas: Any, neutral_threshold: Any = 0.0) -> np.ndarray:
    """Classify per-gene effects as negative (-1), neutral (0), or positive (+1)."""
    delta = _vector(deltas, "deltas")
    threshold = np.asarray(neutral_threshold, dtype=float)
    if threshold.ndim > 1:
        raise ValueError("neutral_threshold must be a scalar or one-dimensional vector")
    try:
        threshold = np.broadcast_to(threshold, delta.shape)
    except ValueError as exc:
        raise ValueError("neutral_threshold is not broadcastable to the gene vector") from exc
    if not np.isfinite(threshold).all() or np.any(threshold < 0.0):
        raise ValueError("neutral_threshold must be finite and non-negative")
    out = np.zeros(delta.shape, dtype=np.int8)
    out[delta > threshold] = 1
    out[delta < -threshold] = -1
    return out


def _macro_recall_and_f1(true_class: np.ndarray, pred_class: np.ndarray) -> tuple[float, float, dict[str, dict[str, float | int]]]:
    labels = sorted(set(int(x) for x in true_class) | set(int(x) for x in pred_class))
    f1s: list[float] = []
    details: dict[str, dict[str, float | int]] = {}
    for label in labels:
        tp = int(np.sum((true_class == label) & (pred_class == label)))
        fn = int(np.sum((true_class == label) & (pred_class != label)))
        fp = int(np.sum((true_class != label) & (pred_class == label)))
        support = tp + fn
        recall = tp / support if support else 0.0
        precision = tp / (tp + fp) if tp + fp else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1s.append(f1)
        details[CLASS_NAMES[label]] = {
            "support": support,
            "predicted": tp + fp,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    true_labels = sorted(set(int(x) for x in true_class))
    balanced_recalls = [
        float(np.sum((true_class == label) & (pred_class == label))) / int(np.sum(true_class == label))
        for label in true_labels
    ]
    return float(np.mean(balanced_recalls)), float(np.mean(f1s)), details


def perturbation_effect_metrics(
    true_delta: Any,
    predicted_delta: Any,
    *,
    neutral_threshold: Any = 0.0,
) -> dict[str, Any]:
    """Score perturbation effects against neutral-aware classes and a no-op baseline.

    delta_skill_vs_noop = 1 - MSE(predicted, true) / MSE(0, true).
    Positive beats no-op, zero ties, and negative is worse. It is undefined
    when the true perturbation has zero total squared effect.
    """
    truth = _vector(true_delta, "true_delta")
    pred = _vector(predicted_delta, "predicted_delta")
    if truth.shape != pred.shape:
        raise ValueError("true_delta and predicted_delta must have the same shape")
    true_class = classify_effects(truth, neutral_threshold)
    pred_class = classify_effects(pred, neutral_threshold)
    macro_recall, macro_f1, class_details = _macro_recall_and_f1(true_class, pred_class)
    mse = float(np.mean((pred - truth) ** 2))
    noop_mse = float(np.mean(truth ** 2))
    skill = (1.0 - mse / noop_mse) if noop_mse > np.finfo(float).eps else None
    true_abs = float(np.mean(np.abs(truth)))
    pred_abs = float(np.mean(np.abs(pred)))
    magnitude_ratio = pred_abs / true_abs if true_abs > np.finfo(float).eps else None
    active = true_class != 0
    active_direction_accuracy = float(np.mean(pred_class[active] == true_class[active])) if np.any(active) else None
    confusion = {
        truth_name: {
            pred_name: int(np.sum((true_class == truth_label) & (pred_class == pred_label)))
            for pred_label, pred_name in [(-1, "negative"), (0, "neutral"), (1, "positive")]
        }
        for truth_label, truth_name in [(-1, "negative"), (0, "neutral"), (1, "positive")]
    }
    return {
        "n_genes": int(truth.size),
        "delta_mse": mse,
        "no_op_mse": noop_mse,
        "delta_skill_vs_noop": float(skill) if skill is not None else None,
        "mean_absolute_effect_ratio_pred_over_true": float(magnitude_ratio) if magnitude_ratio is not None else None,
        "three_class_direction_accuracy": float(np.mean(true_class == pred_class)),
        "three_class_balanced_accuracy": macro_recall,
        "three_class_macro_f1": macro_f1,
        "non_neutral_direction_accuracy": active_direction_accuracy,
        "true_class_fraction": {name: float(np.mean(true_class == label)) for label, name in [(-1, "negative"), (0, "neutral"), (1, "positive")]},
        "predicted_class_fraction": {name: float(np.mean(pred_class == label)) for label, name in [(-1, "negative"), (0, "neutral"), (1, "positive")]},
        "per_class": class_details,
        "confusion_matrix": confusion,
        "neutral_threshold": np.asarray(neutral_threshold, dtype=float).tolist(),
        "direction_metric_note": "Threshold must be set from control-only null contrasts or preregistered units.",
    }


def control_split_perturbation_metrics(
    true_perturbed_cells: Any,
    predicted_perturbed_cells: Any,
    control_for_truth_cells: Any,
    control_for_prediction_cells: Any,
    *,
    neutral_threshold: Any = 0.0,
) -> dict[str, Any]:
    """Compare observed and predicted effects against disjoint control references.

    The observed effect is mean(true_perturbed) - mean(control_for_truth).
    The predicted effect is mean(predicted_perturbed) - mean(control_for_prediction).
    Pass explicit non-overlapping IDs to audit_control_split before scoring.
    Prefer independent biological replicates over a cell-only split.
    """
    true_cells = _matrix(true_perturbed_cells, "true_perturbed_cells")
    pred_cells = _matrix(predicted_perturbed_cells, "predicted_perturbed_cells")
    control_truth = _matrix(control_for_truth_cells, "control_for_truth_cells")
    control_pred = _matrix(control_for_prediction_cells, "control_for_prediction_cells")
    gene_count = true_cells.shape[1]
    for name, matrix in [
        ("predicted_perturbed_cells", pred_cells),
        ("control_for_truth_cells", control_truth),
        ("control_for_prediction_cells", control_pred),
    ]:
        if matrix.shape[1] != gene_count:
            raise ValueError(f"{name} must use the same gene count/order as true_perturbed_cells")
    true_delta = np.mean(true_cells, axis=0) - np.mean(control_truth, axis=0)
    predicted_delta = np.mean(pred_cells, axis=0) - np.mean(control_pred, axis=0)
    return {
        "control_reference_mode": "disjoint_control_split",
        "true_delta": true_delta.tolist(),
        "predicted_delta": predicted_delta.tolist(),
        "effect_metrics": perturbation_effect_metrics(true_delta, predicted_delta, neutral_threshold=neutral_threshold),
        "control_cells_for_truth": int(control_truth.shape[0]),
        "control_cells_for_prediction": int(control_pred.shape[0]),
        "control_split_warning": "Disjoint cells do not guarantee independent biological replicates. Prefer donor/sample-level disjointness.",
    }


def distribution_calibration_metrics(
    true_cells: Any,
    predicted_cells: Any,
    *,
    variance_floor: float = 1e-12,
) -> dict[str, Any]:
    """Diagnose response variance compression in predicted cell distributions."""
    truth = _matrix(true_cells, "true_cells")
    pred = _matrix(predicted_cells, "predicted_cells")
    if truth.shape[1] != pred.shape[1]:
        raise ValueError("true_cells and predicted_cells must have the same gene count/order")
    if variance_floor <= 0 or not np.isfinite(variance_floor):
        raise ValueError("variance_floor must be finite and positive")
    true_var = np.var(truth, axis=0, ddof=1)
    pred_var = np.var(pred, axis=0, ddof=1)
    valid = true_var > variance_floor
    if not np.any(valid):
        return {
            "median_predicted_to_true_variance_ratio": None,
            "fraction_genes_underdispersed_0_8": None,
            "n_genes_with_estimable_true_variance": 0,
        }
    ratios = pred_var[valid] / true_var[valid]
    return {
        "median_predicted_to_true_variance_ratio": float(np.median(ratios)),
        "fraction_genes_underdispersed_0_8": float(np.mean(ratios < 0.8)),
        "n_genes_with_estimable_true_variance": int(np.sum(valid)),
    }


def combinatorial_interaction_metrics(
    true_delta_a: Any,
    true_delta_b: Any,
    true_delta_ab: Any,
    predicted_delta_a: Any,
    predicted_delta_b: Any,
    predicted_delta_ab: Any,
    *,
    neutral_threshold: Any = 0.0,
) -> dict[str, Any]:
    """Compare non-additive pairwise effects: delta(A+B) - delta(A) - delta(B)."""
    vectors = [
        _vector(true_delta_a, "true_delta_a"),
        _vector(true_delta_b, "true_delta_b"),
        _vector(true_delta_ab, "true_delta_ab"),
        _vector(predicted_delta_a, "predicted_delta_a"),
        _vector(predicted_delta_b, "predicted_delta_b"),
        _vector(predicted_delta_ab, "predicted_delta_ab"),
    ]
    shape = vectors[0].shape
    if any(v.shape != shape for v in vectors[1:]):
        raise ValueError("all single and combinatorial delta vectors must have identical shape/order")
    ta, tb, tab, pa, pb, pab = vectors
    true_interaction = tab - ta - tb
    predicted_interaction = pab - pa - pb
    scores = perturbation_effect_metrics(true_interaction, predicted_interaction, neutral_threshold=neutral_threshold)
    return {
        "interaction_definition": "delta_AB - delta_A - delta_B",
        "interaction_effect_metrics": scores,
        "true_interaction_delta": true_interaction.tolist(),
        "predicted_interaction_delta": predicted_interaction.tolist(),
    }
