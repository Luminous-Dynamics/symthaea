#!/usr/bin/env python3
"""Research-only crossed-inference stress suite for MEL-HEAR-005.

Compares a one-way work bootstrap, a row/column pigeonhole bootstrap, and a
specialized intercept-only two-way cluster-sandwich diagnostic. Not production
inference. The DGPs are balanced or incomplete crossed random-effects panels.
"""
from __future__ import annotations

import json
import math
import platform

import numpy as np

T975_BY_DF = {
    4: 2.7764451051977987,
    7: 2.3646242510102993,
    19: 2.093024054408263,
}


def pigeonhole_interval(y, mask, replicates, rng):
    works, performers = y.shape
    work_counts = rng.multinomial(
        works, np.full(works, 1.0 / works), size=replicates
    )
    performer_counts = rng.multinomial(
        performers, np.full(performers, 1.0 / performers), size=replicates
    )
    weights = (
        work_counts[:, :, None]
        * performer_counts[:, None, :]
        * mask[None, :, :]
    )
    denominator = weights.sum(axis=(1, 2))
    numerator = (weights * y[None, :, :]).sum(axis=(1, 2))
    values = np.divide(
        numerator,
        denominator,
        out=np.full(replicates, np.nan),
        where=denominator > 0,
    )
    values = values[np.isfinite(values)]
    if len(values) < 0.95 * replicates:
        return None
    return np.quantile(values, [0.025, 0.975])


def work_only_interval(y, mask, replicates, rng):
    works = y.shape[0]
    work_counts = rng.multinomial(
        works, np.full(works, 1.0 / works), size=replicates
    )
    weights = work_counts[:, :, None] * mask[None, :, :]
    denominator = weights.sum(axis=(1, 2))
    numerator = (weights * y[None, :, :]).sum(axis=(1, 2))
    values = np.divide(
        numerator,
        denominator,
        out=np.full(replicates, np.nan),
        where=denominator > 0,
    )
    values = values[np.isfinite(values)]
    if len(values) < 0.95 * replicates:
        return None
    return np.quantile(values, [0.025, 0.975])


def two_way_cluster_sandwich_interval(y, mask):
    """Intercept-only CGM-style inclusion-exclusion diagnostic.

    Applies finite cluster factors to work, performer and non-empty cell score
    sums, then uses a Student-t reference with min(G_work-1, G_performer-1)
    degrees of freedom. This is not a general regression CRVE implementation,
    CR2, or a multiway wild-cluster bootstrap.
    """
    works, performers = y.shape
    observed = int(mask.sum())
    if works < 2 or performers < 2 or observed < 2:
        return None

    estimate = float(y[mask].mean())
    residual = np.where(mask, y - estimate, 0.0)
    work_scores = residual.sum(axis=1)
    performer_scores = residual.sum(axis=0)

    work_component = (works / (works - 1)) * float(np.sum(work_scores**2))
    performer_component = (performers / (performers - 1)) * float(
        np.sum(performer_scores**2)
    )
    intersection_component = (observed / (observed - 1)) * float(
        np.sum(residual**2)
    )
    variance = (
        work_component + performer_component - intersection_component
    ) / (observed**2)

    if not math.isfinite(variance) or variance <= 0.0:
        return None

    degrees_freedom = min(works - 1, performers - 1)
    critical = T975_BY_DF.get(degrees_freedom)
    if critical is None:
        raise ValueError(
            f"no frozen Student-t critical value for df={degrees_freedom}"
        )
    half_width = critical * math.sqrt(variance)
    return estimate - half_width, estimate + half_width


def build_panel(works, performers, rng, mask_mode, effect_mode, nested_sessions):
    work_sd, performer_sd, cell_sd = 0.18, 0.30, 0.30

    if effect_mode == "gaussian":
        work_effect = rng.normal(0.0, work_sd, size=(works, 1))
        performer_effect = rng.normal(0.0, performer_sd, size=(1, performers))
    elif effect_mode == "t3":
        work_effect = (
            rng.standard_t(3, size=(works, 1)) * work_sd / math.sqrt(3)
        )
        performer_effect = (
            rng.standard_t(3, size=(1, performers))
            * performer_sd
            / math.sqrt(3)
        )
    elif effect_mode == "single_high_leverage":
        if works < 2 or performers < 2:
            raise ValueError("high-leverage control needs at least two clusters per axis")
        work_effect = rng.normal(0.0, work_sd, size=(works, 1))
        performer_effect = rng.normal(0.0, performer_sd, size=(1, performers))
        # Paired positive/negative outliers preserve a zero finite-panel mean.
        work_effect[0, 0], work_effect[1, 0] = 4 * work_sd, -4 * work_sd
        performer_effect[0, 0], performer_effect[0, 1] = (
            4 * performer_sd,
            -4 * performer_sd,
        )
    else:
        raise ValueError(f"unknown effect mode: {effect_mode}")

    if nested_sessions:
        sessions_per_cell = rng.integers(1, 6, size=(works, performers))
        session_mean = rng.normal(0.0, 0.6, size=(works, performers))
        session_mean /= np.sqrt(sessions_per_cell)
        cell_effect = rng.normal(0.0, cell_sd, size=(works, performers))
        cell_effect += session_mean
    else:
        cell_effect = rng.normal(0.0, cell_sd, size=(works, performers))

    y = work_effect + performer_effect + cell_effect

    if mask_mode == "complete":
        mask = np.ones((works, performers), dtype=bool)
    elif mask_mode == "mcar70":
        mask = rng.random((works, performers)) < 0.70
    elif mask_mode == "unbalanced":
        work_propensity = rng.uniform(0.25, 1.0, size=works)
        performer_propensity = rng.uniform(0.25, 1.0, size=performers)
        edge_probability = np.outer(work_propensity, performer_propensity)
        mask = rng.random((works, performers)) < edge_probability
    else:
        raise ValueError(f"unknown mask mode: {mask_mode}")

    # Keep each declared cluster represented. This adds no outcome-dependent
    # selection and makes the resampling axes explicit in every replicate.
    for work_index in range(works):
        if not mask[work_index].any():
            mask[work_index, rng.integers(performers)] = True
    for performer_index in range(performers):
        if not mask[:, performer_index].any():
            mask[rng.integers(works), performer_index] = True

    return y, mask


def run_scenario(
    name, works, performers, simulations, bootstrap_replicates,
    mask_mode, effect_mode, nested_sessions, seed,
):
    rng = np.random.default_rng(seed)
    methods = {
        "work_only": {"covered": 0, "widths": [], "invalid": 0},
        "pigeonhole": {"covered": 0, "widths": [], "invalid": 0},
        "two_way_cluster_sandwich": {"covered": 0, "widths": [], "invalid": 0},
    }
    estimates = []

    for _ in range(simulations):
        y, mask = build_panel(
            works, performers, rng, mask_mode, effect_mode, nested_sessions
        )
        estimate = float(y[mask].mean())
        estimates.append(estimate)
        pigeonhole = pigeonhole_interval(y, mask, bootstrap_replicates, rng)
        work_interval = work_only_interval(y, mask, bootstrap_replicates, rng)
        sandwich = two_way_cluster_sandwich_interval(y, mask)

        for method, interval in (
            ("work_only", work_interval),
            ("pigeonhole", pigeonhole),
            ("two_way_cluster_sandwich", sandwich),
        ):
            if interval is None:
                methods[method]["invalid"] += 1
                continue
            methods[method]["covered"] += int(
                interval[0] <= 0.0 <= interval[1]
            )
            methods[method]["widths"].append(float(interval[1] - interval[0]))

    result_methods = {}
    for method, values in methods.items():
        coverage = values["covered"] / simulations
        result_methods[method] = {
            "coverage": coverage,
            "coverage_monte_carlo_se": math.sqrt(
                coverage * (1.0 - coverage) / simulations
            ),
            "mean_interval_width": (
                float(np.mean(values["widths"])) if values["widths"] else None
            ),
            "invalid_interval_count": values["invalid"],
        }

    return {
        "scenario": name,
        "works": works,
        "performers": performers,
        "simulations": simulations,
        "bootstrap_replicates": bootstrap_replicates,
        "mask_mode": mask_mode,
        "effect_mode": effect_mode,
        "nested_sessions": nested_sessions,
        "methods": result_methods,
        "estimate_mean": float(np.mean(estimates)),
        "estimate_sd": float(np.std(estimates, ddof=1)),
        "seed": seed,
    }


def main():
    simulations, bootstrap_replicates = 1_000, 399
    scenarios = [
        run_scenario("complete-30x5", 30, 5, simulations, bootstrap_replicates, "complete", "gaussian", False, 100),
        run_scenario("complete-30x8", 30, 8, simulations, bootstrap_replicates, "complete", "gaussian", False, 101),
        run_scenario("unbalanced-mcar70-30x20", 30, 20, simulations, bootstrap_replicates, "mcar70", "gaussian", False, 102),
        run_scenario("unbalanced-heterogeneous-30x20", 30, 20, simulations, bootstrap_replicates, "unbalanced", "gaussian", False, 103),
        run_scenario("heavy-tail-t3-30x20", 30, 20, simulations, bootstrap_replicates, "complete", "t3", False, 104),
        run_scenario("high-leverage-balanced-zero-sum", 30, 20, simulations, bootstrap_replicates, "complete", "single_high_leverage", False, 105),
        run_scenario("nested-session-heteroskedastic-30x20", 30, 20, simulations, bootstrap_replicates, "mcar70", "gaussian", True, 106),
    ]

    report = {
        "schema": "mel-hear-005-unbalanced-small-axis-v0",
        "research_only": True,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "nominal_confidence_level": 0.95,
        "simulations_per_scenario": simulations,
        "bootstrap_replicates": bootstrap_replicates,
        "random_effect_standard_deviations": {
            "source_work": 0.18,
            "performer": 0.30,
            "cell": 0.30,
            "nested_session": 0.60,
        },
        "methods": {
            "work_only": "One-way source-work pairs bootstrap; each sampled work contributes its observed cell records.",
            "two_way_pigeonhole": "Independently resample source-work and performer clusters; each observed cell receives product multiplicity; normalize by the realized observed-cell weight sum.",
            "two_way_cluster_sandwich": "Intercept-only two-way cluster sandwich, inclusion-exclusion of work, performer and work-performer-cell score sums; finite cluster factors W/(W-1), P/(P-1), N/(N-1); Student-t reference with min(W-1,P-1) degrees of freedom. Research diagnostic only, not CR2 or wild-cluster bootstrap.",
        },
        "scenarios": scenarios,
        "limitations": [
            "The estimand is the equal-observed-work-performer-cell mean in each generated incidence panel.",
            "Incomplete panels are generated by outcome-independent missing-edge mechanisms; informative missingness is not modeled.",
            "Nested-session effects are aggregated to one cell mean with heteroskedastic session contribution; sessions are not directly resampled in this v0.",
            "The high-leverage scenario inserts balanced zero-sum positive/negative work and performer effects; high coverage can be conservative rather than superior.",
            "The two-way cluster-sandwich interval is a specialized intercept-only diagnostic, not a general regression implementation, CR2, or multiway wild-cluster bootstrap.",
            "No real performer identity, sampling-frame representativeness, annotation truth, rights or consent is authenticated.",
            "Synthetic results do not establish model superiority or real-cohort population inference.",
        ],
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
