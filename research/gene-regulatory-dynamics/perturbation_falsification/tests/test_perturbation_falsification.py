import csv
from pathlib import Path
import sys

PACKAGE_PARENT = Path(__file__).resolve().parents[1].parent
sys.path.insert(0, str(PACKAGE_PARENT))

import numpy as np
import pytest

from perturbation_falsification import (
    SplitRow, audit_control_split, audit_split, classify_effects,
    combinatorial_interaction_metrics, control_split_perturbation_metrics,
    distribution_calibration_metrics, dynamic_range_fraction,
    estimate_neutral_thresholds, perturbation_effect_metrics,
)
from perturbation_falsification.audit_published_metrics import summarize_csv


def test_neutral_class_and_thresholds():
    assert classify_effects([-2, -0.01, 0, 0.01, 2], 0.02).tolist() == [-1, 0, 0, 0, 1]
    null = np.array([[0.1, -0.2], [-0.2, 0.1], [0.3, 0.4], [-0.4, -0.5]])
    np.testing.assert_allclose(estimate_neutral_thresholds(null, quantile=0.5, absolute_floor=0.15), [0.25, 0.3])


def test_noop_does_not_win_neutral_aware_response_score():
    truth = np.array([-1.0] * 70 + [1.0] * 30)
    result = perturbation_effect_metrics(truth, np.zeros_like(truth), neutral_threshold=0.1)
    assert result["three_class_balanced_accuracy"] == 0.0
    assert result["delta_skill_vs_noop"] == pytest.approx(0.0)
    assert result["predicted_class_fraction"]["neutral"] == 1.0


def test_positive_model_skill_and_wrong_model_penalty():
    truth = np.array([-1.0, -0.5, 0.5, 2.0])
    good = perturbation_effect_metrics(truth, truth * 0.8, neutral_threshold=0.05)
    bad = perturbation_effect_metrics(truth, -truth * 2.0)
    assert good["delta_skill_vs_noop"] > 0
    assert bad["delta_skill_vs_noop"] < 0


def test_disjoint_control_references_create_separate_deltas():
    ct = np.array([[1.0, 2.0], [1.2, 1.8], [0.8, 2.1]])
    cp = np.array([[0.9, 2.1], [1.1, 2.0], [1.0, 1.9]])
    yt = ct + np.array([0.5, -0.4])
    yp = cp + np.array([0.4, -0.3])
    result = control_split_perturbation_metrics(yt, yp, ct, cp, neutral_threshold=0.05)
    np.testing.assert_allclose(result["true_delta"], [0.5, -0.4])
    np.testing.assert_allclose(result["predicted_delta"], [0.4, -0.3])


def test_split_audit_detects_shared_control_cells_and_replicates():
    result = audit_control_split(
        ["c1", "c2"], ["c2", "c3"],
        truth_replicate_ids=["rep1"], prediction_replicate_ids=["rep1"],
        require_replicate_disjointness=True,
    )
    assert not result["passed"]
    assert result["n_overlapping_control_ids"] == 1
    assert result["n_overlapping_replicate_ids"] == 1


def test_task_split_audit_catches_unseen_perturbation_leakage():
    rows = [
        SplitRow("s1", "train", "KO_A", ("A",), "T", "ds"),
        SplitRow("s2", "test", "KO_A", ("A",), "T", "ds"),
    ]
    result = audit_split(rows, task="unseen_perturbation")
    assert not result["passed"]
    assert any("perturbation leakage" in error for error in result["errors"])


def test_combinatorial_metric_measures_non_additive_residual():
    a, b = np.array([0.1, 0.2]), np.array([0.2, 0.1])
    true_ab = a + b + np.array([1.0, -1.0])
    pred_ab = a + b
    result = combinatorial_interaction_metrics(a, b, true_ab, a, b, pred_ab, neutral_threshold=1e-8)
    assert result["true_interaction_delta"] == pytest.approx([1.0, -1.0])
    assert result["interaction_effect_metrics"]["non_neutral_direction_accuracy"] == 0.0


def test_variance_diagnostic_finds_compressed_predictions():
    rng = np.random.default_rng(11)
    true = rng.normal(0, 1, size=(200, 4))
    pred = rng.normal(0, 0.4, size=(250, 4))
    result = distribution_calibration_metrics(true, pred)
    assert result["median_predicted_to_true_variance_ratio"] < 0.3
    assert result["fraction_genes_underdispersed_0_8"] == 1.0


def test_dynamic_range_fraction_higher_and_lower_metrics():
    assert dynamic_range_fraction(0.2, 0.6, 1.0, direction="higher") == pytest.approx(0.5, abs=2e-6)
    assert dynamic_range_fraction(4.0, 2.0, 0.0, direction="lower") == pytest.approx(0.5, abs=2e-6)


def test_published_csv_audit_requires_and_summarizes_noop(tmp_path):
    path = tmp_path / "task.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "delta_agreement_acc", "Pearson_Correlation_delta", "R_squared"])
        writer.writeheader()
        writer.writerow({"model": "NoPerturb", "delta_agreement_acc": "0.7", "Pearson_Correlation_delta": "0", "R_squared": "0.9"})
        writer.writerow({"model": "NoPerturb", "delta_agreement_acc": "0.5", "Pearson_Correlation_delta": "0", "R_squared": "0.8"})
    result = summarize_csv(path, task="test")
    assert result["no_perturbation"]["mean"]["delta_agreement_acc"] == pytest.approx(0.6)
    assert result["no_perturbation"]["mean"]["Pearson_Correlation_delta"] == 0.0
