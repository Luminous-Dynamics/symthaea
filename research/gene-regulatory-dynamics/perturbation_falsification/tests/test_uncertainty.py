import numpy as np
import pytest
from perturbation_falsification import paired_cluster_bootstrap


def test_paired_cluster_bootstrap_detects_positive_effect_on_independent_units():
    ids = ["donor-1", "donor-2", "donor-3", "donor-4", "donor-5"]
    candidate = np.array([0.4, 0.5, 0.3, 0.6, 0.4])
    comparator = np.array([0.1, 0.2, 0.0, 0.3, 0.1])
    result = paired_cluster_bootstrap(ids, candidate, comparator, n_resamples=3000, seed=11)
    assert result["n_independent_units"] == 5
    assert result["mean_paired_difference"] == pytest.approx(0.3)
    assert result["percentile_interval"][0] > 0.0
    assert result["bootstrap_probability_candidate_better"] == 1.0


def test_paired_cluster_bootstrap_is_reproducible():
    args = (["r1", "r2", "r3"], [0.3, 0.5, 0.4], [0.2, 0.2, 0.1])
    assert paired_cluster_bootstrap(*args, n_resamples=500, seed=9) == paired_cluster_bootstrap(*args, n_resamples=500, seed=9)


def test_paired_cluster_bootstrap_reflects_negative_difference():
    result = paired_cluster_bootstrap(
        ["r1", "r2", "r3", "r4"], [0.1, 0.2, 0.1, 0.2],
        [0.3, 0.4, 0.3, 0.4], n_resamples=1000, seed=3,
    )
    assert result["percentile_interval"][1] < 0.0
    assert result["bootstrap_probability_candidate_better"] == 0.0


def test_paired_cluster_bootstrap_rejects_pseudoreplicated_unit_ids():
    with pytest.raises(ValueError, match="aggregate within each biological unit"):
        paired_cluster_bootstrap(["donor-A", "donor-A", "donor-B"], [1, 2, 3], [0, 0, 0])


def test_paired_cluster_bootstrap_validates_inputs():
    ids = ["r1", "r2"]
    with pytest.raises(ValueError, match="n_resamples"):
        paired_cluster_bootstrap(ids, [1, 1], [0, 0], n_resamples=20)
    with pytest.raises(ValueError, match="confidence_level"):
        paired_cluster_bootstrap(ids, [1, 1], [0, 0], confidence_level=1.0)
