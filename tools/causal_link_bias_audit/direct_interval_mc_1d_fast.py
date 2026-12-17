#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""1+1D high-density direct link test via null-coordinate dominance queries.

For q in the future cone, p lies in the open Alexandrov interval (0,q) iff
u_p < u_q and v_p < v_q for u=t+x, v=t-x. Sorting by u and maintaining the
prefix minimum of v gives an O(N log N) direct interval-emptiness detector.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import causal_link_bias_audit as theory


def sample_future_cone_1d(rng: np.random.Generator, rho: float, T: float):
    if rho <= 0 or T <= 0:
        raise ValueError("rho and T must be positive")
    # V(J+(0) intersect {t<T}) = T^2 in 1+1 dimensions.
    n = int(rng.poisson(rho * T * T))
    if n == 0:
        return np.empty(0), np.empty(0), np.empty(0)
    t = T * np.sqrt(rng.random(n))
    direction = rng.choice(np.array([-1.0, 1.0]), size=n)
    radius = t * rng.random(n)
    x = direction * radius
    tau = np.sqrt(np.maximum(0.0, t * t - x * x))
    return t, x, tau


def root_link_mask_null_fast(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Return whether each sprinkled point is linked to the origin."""
    if t.ndim != 1 or x.ndim != 1 or len(t) != len(x):
        raise ValueError("t and x must be one-dimensional arrays of equal length")
    n = len(t)
    if n == 0:
        return np.empty(0, dtype=bool)
    u = t + x
    v = t - x
    order = np.argsort(u, kind="stable")
    us = u[order]
    vs = v[order]
    # Strict null-coordinate inequalities are equivalent to the open
    # timelike interval condition. Exact u ties are handled as a group.
    if np.all(us[1:] != us[:-1]):
        prefix_min = np.minimum.accumulate(vs)
        previous_min = np.empty(n, dtype=float)
        previous_min[0] = np.inf
        previous_min[1:] = prefix_min[:-1]
        linked_sorted = previous_min >= vs
    else:
        linked_sorted = np.empty(n, dtype=bool)
        starts = np.flatnonzero(np.r_[True, us[1:] != us[:-1]])
        ends = np.r_[starts[1:], n]
        previous_min = np.inf
        for start, end in zip(starts, ends):
            linked_sorted[start:end] = previous_min >= vs[start:end]
            previous_min = min(previous_min, float(np.min(vs[start:end])))
    linked = np.empty(n, dtype=bool)
    linked[order] = linked_sorted
    return linked


def run(rho: float, T: float, runs: int, seed: int,
        bootstrap_reps: int = 5000) -> dict:
    if rho <= 0 or T <= 0 or runs <= 1 or bootstrap_reps <= 0:
        raise ValueError("rho,T must be positive; runs must exceed one; bootstrap_reps positive")
    counts = []
    points = []
    tau_sums = []
    per_run = []
    scale = (rho * theory.v_d(1)) ** 0.5
    for r in range(runs):
        run_seed = seed + r
        rng = np.random.default_rng(run_seed)
        t, x, tau = sample_future_cone_1d(rng, rho, T)
        links = root_link_mask_null_fast(t, x)
        count = int(links.sum())
        scaled = tau[links] * scale
        counts.append(count)
        points.append(len(t))
        tau_sums.append(float(scaled.sum()))
        per_run.append({
            "run": r, "seed": run_seed, "points": len(t), "root_links": count,
            "mean_hat_tau": float(scaled.mean()) if count else None,
        })
    c = np.asarray(counts, dtype=float)
    sums = np.asarray(tau_sums, dtype=float)
    observed = float(c.mean())
    observed_se = float(c.std(ddof=1) / math.sqrt(runs))
    tau_mean = float(sums.sum() / c.sum())
    boot_rng = np.random.default_rng(seed + 7919)
    boot_count = []
    boot_tau = []
    for _ in range(bootstrap_reps):
        ix = boot_rng.integers(0, runs, size=runs)
        boot_count.append(float(c[ix].mean()))
        denom = float(c[ix].sum())
        if denom > 0:
            boot_tau.append(float(sums[ix].sum() / denom))
    expected_degree = theory.expected_root_degree(1, rho, T)
    expected_tau = theory.mean_tau_milne(1, rho, T)
    return {
        "suite": "CAUSAL-LINK-1D-NULL-COORDINATE-MC-001",
        "version": "0.1.0",
        "primary_label": "SIMULATION",
        "dimension": "1+1",
        "rho": rho,
        "T": T,
        "runs": runs,
        "seed_base": seed,
        "points_total": int(sum(points)),
        "points_mean": float(np.mean(points)),
        "root_links_total": int(sum(counts)),
        "observed_root_link_mean": observed,
        "observed_root_link_mean_se": observed_se,
        "observed_root_link_mean_cluster_bootstrap_95pct": [
            float(np.quantile(boot_count, 0.025)),
            float(np.quantile(boot_count, 0.975)),
        ],
        "eq9_expected_root_link_mean": expected_degree,
        "root_link_relative_difference_percent": 100 * (observed / expected_degree - 1),
        "observed_link_weighted_mean_hat_tau": tau_mean,
        "observed_link_weighted_mean_hat_tau_cluster_bootstrap_95pct": [
            float(np.quantile(boot_tau, 0.025)),
            float(np.quantile(boot_tau, 0.975)),
        ],
        "eq17_finite_cone_mean_hat_tau": expected_tau,
        "eq17_inside_cluster_bootstrap_95pct": bool(
            np.quantile(boot_tau, 0.025) <= expected_tau <= np.quantile(boot_tau, 0.975)
        ),
        "detector": "direct strict Alexandrov-interval emptiness via 1+1D null-coordinate dominance; no analytic acceptance rule",
        "algorithm": "stable sort by u=t+x; prefix-min query on v=t-x; exact u-tie groups handled before prefix update",
        "run_receipts": per_run,
        "limitations": [
            "1+1D only; not a d=2 or d=3 replication.",
            "Finite Poisson sprinklings; no asymptotic limit established.",
            "The analytic Eq. 9 and Eq. 17 checks are separate integrals.",
            "This simulation does not resolve discrepancies in the source paper's Table I.",
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rho", type=float, default=128000.0)
    parser.add_argument("--T", type=float, default=1.0)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--bootstrap-reps", type=int, default=5000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = run(args.rho, args.T, args.runs, args.seed, args.bootstrap_reps)
    result["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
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
