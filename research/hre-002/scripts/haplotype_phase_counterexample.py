# Copyright (C) 2026 Tristan Stoltz / Luminous Dynamics
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic HAP-002 phase counterexample; not a biological simulator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np


def _fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    design_train = np.column_stack((np.ones(len(x_train)), x_train))
    design_test = np.column_stack((np.ones(len(x_test)), x_test))
    beta = np.linalg.lstsq(design_train, y_train, rcond=None)[0]
    return design_test @ beta


def _mean_interval(values: list[float]) -> dict[str, float | list[float]]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1))
    # Normal approximation is used for this synthetic diagnostic only.
    half = NormalDist().inv_cdf(0.975) * sd / np.sqrt(len(arr))
    return {"mean": mean, "sd": sd, "normal_interval_95": [float(mean-half), float(mean+half)]}


def simulate_once(
    seed: int,
    n: int,
    cis_effect: float,
    noise_sd: float,
    phase_error_rate: float,
    interaction_present: bool,
) -> dict[str, float]:
    if n < 100:
        raise ValueError("n must be at least 100")
    if not 0.0 <= phase_error_rate <= 0.5:
        raise ValueError("phase_error_rate must be in [0, 0.5]")
    rng = np.random.default_rng(seed)

    # Restrict the fixture to double-heterozygous individuals. Their unphased
    # dosage is (1, 1) in both configurations:
    # cis: 11 | 00; trans: 10 | 01.
    true_cis = rng.binomial(1, 0.5, n).astype(np.float64)
    dosage_a = np.ones(n, dtype=np.float64)
    dosage_b = np.ones(n, dtype=np.float64)

    phase_flip = rng.binomial(1, phase_error_rate, n).astype(np.float64)
    observed_cis = np.logical_xor(true_cis.astype(bool), phase_flip.astype(bool)).astype(np.float64)

    effect = cis_effect if interaction_present else 0.0
    outcome = effect * true_cis + rng.normal(0.0, noise_sd, n)

    order = rng.permutation(n)
    split = int(0.7 * n)
    train, test = order[:split], order[split:]

    # The additive unphased model sees constant dosage columns and cannot
    # distinguish the two haplotype configurations.
    x_dosage = np.column_stack((dosage_a, dosage_b))
    # The phase-aware model adds the cis 11 haplotype indicator.
    x_phase = np.column_stack((dosage_a, dosage_b, observed_cis))

    pred_dosage = _fit_predict(x_dosage[train], outcome[train], x_dosage[test])
    pred_phase = _fit_predict(x_phase[train], outcome[train], x_phase[test])

    return {
        "dosage_rmse": float(np.sqrt(np.mean((outcome[test] - pred_dosage) ** 2))),
        "phase_rmse": float(np.sqrt(np.mean((outcome[test] - pred_phase) ** 2))),
        "phase_label_accuracy": float(np.mean(observed_cis == true_cis)),
        "unphased_dosage_a_unique_values": float(len(np.unique(dosage_a))),
        "unphased_dosage_b_unique_values": float(len(np.unique(dosage_b))),
    }


def generate_report(
    replicates: int = 200,
    n: int = 5000,
    phase_error_rates: tuple[float, ...] = (0.0, 0.1, 0.3, 0.5),
) -> dict[str, Any]:
    if replicates < 3:
        raise ValueError("replicates must be at least 3")
    if not phase_error_rates or any(not 0.0 <= x <= 0.5 for x in phase_error_rates):
        raise ValueError("phase_error_rates must be a non-empty sequence in [0, 0.5]")

    rows: dict[str, Any] = {}
    for present in (True, False):
        condition = "cis_effect_present" if present else "no_cis_effect_negative_control"
        rows[condition] = {}
        for idx, error_rate in enumerate(phase_error_rates):
            results = [
                simulate_once(
                    seed=20300100 + (1000 if present else 5000) + idx * 10000 + rep,
                    n=n,
                    cis_effect=0.8,
                    noise_sd=1.0,
                    phase_error_rate=error_rate,
                    interaction_present=present,
                )
                for rep in range(replicates)
            ]
            dosage = [r["dosage_rmse"] for r in results]
            phase = [r["phase_rmse"] for r in results]
            accuracy = [r["phase_label_accuracy"] for r in results]
            improvements = [(d - p) / d for d, p in zip(dosage, phase)]
            rows[condition][str(error_rate)] = {
                "dosage_rmse": _mean_interval(dosage),
                "phase_aware_rmse": _mean_interval(phase),
                "relative_rmse_improvement": _mean_interval(improvements),
                "phase_label_accuracy": _mean_interval(accuracy),
                "replicates": replicates,
                "n_per_replicate": n,
            }

    return {
        "schema_version": "1.0.0",
        "status": "synthetic_only",
        "design": {
            "population": "double-heterozygous individuals only",
            "cis_configuration": "11|00",
            "trans_configuration": "10|01",
            "unphased_dosages_both_configurations": [1, 1],
            "outcome": "Y = 0.8 * I(cis 11 haplotype) + Normal(0, 1) in positive condition; noise only in negative control",
            "train_test_split": "70/30 random split within each synthetic replicate",
            "seeds": "20301100+ and 20305000+ by condition and phase-error setting",
            "replicates": replicates,
            "n_per_replicate": n,
            "phase_error_rates": list(phase_error_rates),
            "rng": "numpy.default_rng (PCG64)",
        },
        "results": rows,
        "limitations": [
            "This is a deliberately minimal two-locus counterexample, not a population-genetic or molecular-mechanism model.",
            "It conditions on double heterozygotes and does not simulate genome-wide LD, recombination, ancestry, relatedness, sequencing errors or structural variants.",
            "Phase error is represented as independent label flipping; real phasing uncertainty is more structured.",
            "The normal intervals summarize simulation replicates, not biological uncertainty or a clinical prediction interval.",
            "No human data, model checkpoint, clinical data or biological prediction was used.",
            "This demonstrates information loss under unphased dosage only when the outcome depends on phase; it does not establish that a real variant pair has a cis effect.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=200)
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    result = generate_report(args.replicates, args.n)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
