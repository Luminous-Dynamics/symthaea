# Copyright (C) 2026 Tristan Stoltz / Luminous Dynamics
# SPDX-License-Identifier: AGPL-3.0-or-later
#!/usr/bin/env python3
"""Generate deterministic synthetic counterexamples for HRE-002.

This is a benchmark-design fixture, not a biological simulator. It generates
(1) a true genotype-by-background interaction and (2) cohort-specific LD
between a causal variant and a non-causal tag. NumPy is the only dependency.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np


def _t_critical_975(df: int) -> float:
    """Large-df Cornish-Fisher expansion for the two-sided 95% t quantile."""
    if df < 2:
        raise ValueError("at least 3 replicates are required for interval estimation")
    z = NormalDist().inv_cdf(0.975)
    d = float(df)
    term1 = (z**3 + z) / (4.0 * d)
    term2 = (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) / (96.0 * d**2)
    term3 = (3.0 * z**7 + 19.0 * z**5 + 17.0 * z**3 - 15.0 * z) / (384.0 * d**3)
    return z + term1 + term2 + term3


def _ols_beta(y: np.ndarray, x: np.ndarray) -> float:
    design = np.column_stack((np.ones(len(x)), x))
    return float(np.linalg.lstsq(design, y, rcond=None)[0][1])


def _ols_multiple(y: np.ndarray, columns: list[np.ndarray]) -> np.ndarray:
    design = np.column_stack((np.ones(len(y)), *columns))
    return np.linalg.lstsq(design, y, rcond=None)[0][1:]


def _summary(values: list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1))
    half_width = _t_critical_975(len(arr) - 1) * sd / np.sqrt(len(arr))
    return {
        "mean": mean,
        "sd": sd,
        "t_interval_95": [float(mean - half_width), float(mean + half_width)],
    }


@dataclass(frozen=True)
class EffectModificationConfig:
    beta_variant_at_modifier_zero: float = 0.35
    beta_interaction: float = 0.50
    variant_prevalence: float = 0.25
    modifier_prevalence_low: float = 0.15
    modifier_prevalence_high: float = 0.75
    noise_sd: float = 1.0


@dataclass(frozen=True)
class TaggingConfig:
    causal_variant_effect: float = 0.60
    causal_variant_prevalence: float = 0.25
    tag_copy_fidelity_high_ld: float = 0.85
    tag_copy_fidelity_low_ld: float = 0.25
    noise_sd: float = 1.0


def run_effect_modification(
    seed: int, n: int, cfg: EffectModificationConfig
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    result: dict[str, dict[str, float]] = {}
    cohorts = (
        ("background_low_modifier", cfg.modifier_prevalence_low),
        ("background_high_modifier", cfg.modifier_prevalence_high),
    )
    for name, p_modifier in cohorts:
        variant = rng.binomial(1, cfg.variant_prevalence, n).astype(np.float64)
        modifier = rng.binomial(1, p_modifier, n).astype(np.float64)
        outcome = (
            cfg.beta_variant_at_modifier_zero * variant
            + cfg.beta_interaction * variant * modifier
            + rng.normal(0.0, cfg.noise_sd, n)
        )
        coefficients = _ols_multiple(outcome, [variant, modifier, variant * modifier])
        result[name] = {
            "marginal_variant_effect": _ols_beta(outcome, variant),
            "conditional_variant_effect_at_M0": float(coefficients[0]),
            "modifier_main": float(coefficients[1]),
            "interaction": float(coefficients[2]),
        }
    return result


def run_ld_tagging(
    seed: int, n: int, cfg: TaggingConfig
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    result: dict[str, dict[str, float]] = {}
    cohorts = (
        ("cohort_A_high_ld", cfg.tag_copy_fidelity_high_ld),
        ("cohort_B_low_ld", cfg.tag_copy_fidelity_low_ld),
    )
    for name, copy_fidelity in cohorts:
        causal = rng.binomial(1, cfg.causal_variant_prevalence, n).astype(np.float64)
        unrelated_tag_draw = rng.binomial(1, cfg.causal_variant_prevalence, n).astype(np.float64)
        tag = np.where(rng.random(n) < copy_fidelity, causal, unrelated_tag_draw)
        outcome = cfg.causal_variant_effect * causal + rng.normal(0.0, cfg.noise_sd, n)
        adjusted = _ols_multiple(outcome, [causal, tag])
        result[name] = {
            "marginal_tag_effect": _ols_beta(outcome, tag),
            "causal_variant_effect_adjusted_for_tag": float(adjusted[0]),
            "residual_tag_effect_adjusted_for_causal_variant": float(adjusted[1]),
        }
    return result


def generate_report(replicates: int = 200, n: int = 5000) -> dict[str, Any]:
    if replicates < 3:
        raise ValueError("replicates must be at least 3")
    if n < 100:
        raise ValueError("n must be at least 100")

    effect_cfg = EffectModificationConfig()
    tagging_cfg = TaggingConfig()
    effect_rows = [
        run_effect_modification(20261216 + seed, n, effect_cfg)
        for seed in range(replicates)
    ]
    tagging_rows = [
        run_ld_tagging(20271000 + seed, n, tagging_cfg)
        for seed in range(replicates)
    ]

    effect_summary: dict[str, dict[str, dict[str, float]]] = {}
    for cohort in ("background_low_modifier", "background_high_modifier"):
        effect_summary[cohort] = {}
        for metric in effect_rows[0][cohort]:
            effect_summary[cohort][metric] = _summary(
                [row[cohort][metric] for row in effect_rows]
            )

    tagging_summary: dict[str, dict[str, dict[str, float]]] = {}
    for cohort in ("cohort_A_high_ld", "cohort_B_low_ld"):
        tagging_summary[cohort] = {}
        for metric in tagging_rows[0][cohort]:
            tagging_summary[cohort][metric] = _summary(
                [row[cohort][metric] for row in tagging_rows]
            )

    effect_difference = [
        row["background_high_modifier"]["marginal_variant_effect"]
        - row["background_low_modifier"]["marginal_variant_effect"]
        for row in effect_rows
    ]
    ld_difference = [
        row["cohort_A_high_ld"]["marginal_tag_effect"]
        - row["cohort_B_low_ld"]["marginal_tag_effect"]
        for row in tagging_rows
    ]

    return {
        "schema_version": "1.0.0",
        "status": "synthetic_only",
        "configuration": {
            "replicates": replicates,
            "sample_size_per_cohort_per_replicate": n,
            "rng": "numpy.default_rng (PCG64)",
            "effect_modification_seed_start": 20261216,
            "ld_tagging_seed_start": 20271000,
            "effect_modification": asdict(effect_cfg),
            "ld_tagging": asdict(tagging_cfg),
        },
        "true_effect_modification": {
            "cohort_summary": effect_summary,
            "paired_marginal_effect_difference_high_minus_low": _summary(effect_difference),
            "interpretation": (
                "Modifier prevalence changes the marginal variant effect while the "
                "conditional effect at modifier=0 remains fixed. This is a constructed "
                "counterexample, not an estimate of human biology."
            ),
        },
        "ld_tagging_confounding": {
            "cohort_summary": tagging_summary,
            "paired_marginal_tag_effect_difference_high_minus_low": _summary(ld_difference),
            "interpretation": (
                "The tag-marker association changes with LD even though the causal "
                "variant effect is constant. Conditioning on the causal variant drives "
                "the residual tag effect toward zero in this constructed example."
            ),
        },
        "limitations": [
            "Binary variants and one binary modifier are not realistic genome simulations.",
            "No genome-wide LD, structure, relatedness, selection, phasing error or missingness is represented.",
            "No human data, clinical labels, model weights or biological predictions were used.",
            "This does not establish background-dependent effects for any real variant.",
            "The 95% Student-t critical value uses a large-df Cornish-Fisher expansion; validate its approximation before publication-grade inference.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=200)
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    report = generate_report(args.replicates, args.n)
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
