#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Direct interval-emptiness Poisson sprinkling in (d+1)-Minkowski cones.

This deliberately does not use the analytic link probability as an acceptance
rule. It samples a Poisson point process in 0<t<T, |x|<t and tests whether the
open Alexandrov interval between the origin and each candidate is empty.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import causal_link_bias_audit as theory


def cone_volume(d: int, T: float) -> float:
    return theory.omega(d) / (d * (d + 1)) * T ** (d + 1)


def sample_cone(rng: np.random.Generator, d: int, rho: float, T: float):
    n = int(rng.poisson(rho * cone_volume(d, T)))
    if n == 0:
        return np.empty((0,)), np.empty((0, d)), np.empty((0,))
    t = T * rng.random(n) ** (1.0 / (d + 1))
    if d == 1:
        direction = rng.choice(np.array([-1.0, 1.0]), size=(n, 1))
    else:
        direction = rng.normal(size=(n, d))
        norms = np.linalg.norm(direction, axis=1)
        while np.any(norms == 0):
            mask = norms == 0
            direction[mask] = rng.normal(size=(int(mask.sum()), d))
            norms = np.linalg.norm(direction, axis=1)
        direction = direction / norms[:, None]
    radius = t * rng.random(n) ** (1.0 / d)
    x = direction * radius[:, None]
    tau = np.sqrt(np.maximum(0.0, t * t - np.sum(x * x, axis=1)))
    return t, x, tau


def root_link_mask(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Root-link membership by direct interval emptiness, in original order."""
    n = len(t)
    linked = np.zeros(n, dtype=bool)
    if n == 0:
        return linked
    # Only earlier-time points can lie in the open interval to a candidate.
    order = np.argsort(t)
    ts, xs = t[order], x[order]
    eps_scale = 32 * np.finfo(float).eps
    for j in range(n):
        if j == 0:
            linked[order[j]] = True
            continue
        dt = ts[j] - ts[:j]
        dx = xs[j] - xs[:j]
        dist = np.linalg.norm(dx, axis=1)
        inside = dt > dist + eps_scale * np.maximum(
            1.0, np.maximum(np.abs(dt), dist)
        )
        linked[order[j]] = not np.any(inside)
    return linked


def root_link_mask_null_1d(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Independent 1+1D oracle using null coordinates u=t+x, v=t-x."""
    if x.ndim != 2 or x.shape[1] != 1:
        raise ValueError("null-coordinate oracle requires one spatial dimension")
    u = t + x[:, 0]
    v = t - x[:, 0]
    linked = np.ones(len(t), dtype=bool)
    for i in range(len(t)):
        interior = (
            (np.arange(len(t)) != i) & (u < u[i]) & (v < v[i])
        )
        if np.any(interior):
            linked[i] = False
    return linked


def run(rho: float, T: float, runs: int, seed: int) -> dict:
    if rho <= 0 or T <= 0 or runs <= 0:
        raise ValueError("rho, T and runs must be positive")
    rows = []
    for d in (1, 2, 3):
        counts = []
        link_tau_values = []
        point_counts = []
        run_tau_sums = []
        for r in range(runs):
            rng = np.random.default_rng(seed + 1000003 * d + r)
            t, x, tau = sample_cone(rng, d, rho, T)
            linked = root_link_mask(t, x)
            count = int(linked.sum())
            scaled_tau = tau[linked] * (rho * theory.v_d(d)) ** (
                1.0 / (d + 1)
            )
            counts.append(count)
            point_counts.append(len(t))
            run_tau_sums.append(float(np.sum(scaled_tau)))
            if len(scaled_tau):
                link_tau_values.extend(scaled_tau.tolist())

        count_mean = float(np.mean(counts))
        count_se = (
            float(np.std(counts, ddof=1) / math.sqrt(runs))
            if runs > 1 else float("nan")
        )
        obs_tau_mean = (
            float(np.mean(link_tau_values))
            if link_tau_values else float("nan")
        )

        # Cluster bootstrap: one entire sprinkling is the independent unit.
        rng_boot = np.random.default_rng(seed + 9100007 * d)
        counts_arr = np.asarray(counts, dtype=float)
        sums_arr = np.asarray(run_tau_sums, dtype=float)
        boot_tau = []
        for _ in range(3000):
            ix = rng_boot.integers(0, runs, size=runs)
            denom = counts_arr[ix].sum()
            if denom > 0:
                boot_tau.append(sums_arr[ix].sum() / denom)
        if boot_tau:
            tau_ci = [
                float(np.quantile(boot_tau, 0.025)),
                float(np.quantile(boot_tau, 0.975)),
            ]
            tau_boot_se = float(np.std(boot_tau, ddof=1))
        else:
            tau_ci = [float("nan"), float("nan")]
            tau_boot_se = float("nan")

        tau_theory = theory.mean_tau_milne(d, rho, T)
        degree_theory = theory.expected_root_degree(d, rho, T)
        rows.append({
            "d": d,
            "spacetime_dimension": f"{d}+1",
            "runs": runs,
            "mean_points_per_sprinkling": float(np.mean(point_counts)),
            "observed_root_link_mean": count_mean,
            "observed_root_link_mean_se": count_se,
            "eq9_expected_root_link_mean": degree_theory,
            "root_link_relative_difference_percent": (
                100.0 * (count_mean / degree_theory - 1.0)
            ),
            "observed_link_weighted_mean_hat_tau": obs_tau_mean,
            "observed_link_weighted_mean_hat_tau_cluster_bootstrap_95pct": tau_ci,
            "observed_link_weighted_mean_hat_tau_cluster_bootstrap_se": tau_boot_se,
            "eq17_finite_cone_mean_hat_tau": tau_theory,
            "mean_hat_tau_difference": obs_tau_mean - tau_theory,
            "eq17_inside_cluster_bootstrap_95pct": (
                tau_ci[0] <= tau_theory <= tau_ci[1]
            ),
            "total_observed_links": int(sum(counts)),
            "total_observed_points": int(sum(point_counts)),
            "method": (
                "direct interval-emptiness; analytic link probability not "
                "used as acceptance rule"
            ),
        })

    return {
        "suite": "CAUSAL-LINK-DIRECT-INTERVAL-EMPTINESS-MC-001",
        "version": "0.1.0",
        "rho": rho,
        "T": T,
        "runs_per_dimension": runs,
        "seed_base": seed,
        "results": rows,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "theory_source_sha256": hashlib.sha256(Path(theory.__file__).read_bytes()).hexdigest(),
        "numpy_version": np.__version__,
        "primary_label": "SIMULATION",
        "limitations": [
            "The run is at rho=1000, not the paper's rho=128000.",
            "The finite-cone expected values use the separate analytic audit module.",
            "The Cartesian interval detector uses a floating-point near-null margin.",
            "No asymptotic or continuum limit is established.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rho", type=float, default=1000.0)
    parser.add_argument("--T", type=float, default=1.0)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = run(args.rho, args.T, args.runs, args.seed)
    payload = json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
    result["result_sha256"] = hashlib.sha256(payload).hexdigest()
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
