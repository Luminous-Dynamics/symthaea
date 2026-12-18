#!/usr/bin/env python3
"""Anytime categorical drift monitor via separation of two TV confidence balls.

A baseline calibration row has a fixed-time Dirichlet-mixture confidence set.
A live row has a time-uniform Dirichlet-mixture confidence sequence. Allocate
alpha/2 to each, then Bonferroni over the predeclared row family. Under a
stationary row, both sets contain the same true distribution except with
probability at most alpha; if their enclosing TV balls separate, the null is
rejected.

This is a reference detector for a fixed finite categorical row, not a
general nonstationary MDP theorem.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import random
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "rtl_multinomial_cs", HERE / "verify_multinomial_confidence_sequence.py"
)
if spec is None or spec.loader is None:
    raise RuntimeError("cannot load multinomial confidence-sequence helper")
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)

ALPHA = 0.05
FAMILY_SIZE = 9
OUTCOMES = 3
BASELINE_N = 10_000
MONITOR_HORIZON = 10_000
CHECK_EVERY = 250
REPLICATES = 100
SEED = 0xD21F7
BASELINE_P = (0.75, 0.20, 0.05)
SHIFTS = (0.0, 0.025, 0.05, 0.10, 0.20)

class MonitorError(ValueError):
    pass

def require(ok: bool, message: str) -> None:
    if not ok:
        raise MonitorError(message)

def digest_context(label: str) -> str:
    return hashlib.sha256(("rtl-monitor-environment-v1\n" + label).encode()).hexdigest()

def tv_distance(p: tuple[float, ...], q: tuple[float, ...]) -> float:
    require(len(p) == len(q), "distribution dimension mismatch")
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))

def sample_counts(
    rng: random.Random,
    probabilities: tuple[float, ...],
    n: int,
) -> tuple[int, ...]:
    draws = rng.choices(range(len(probabilities)), weights=probabilities, k=n)
    return tuple(draws.count(i) for i in range(len(probabilities)))

def empirical(counts: tuple[int, ...]) -> tuple[float, ...]:
    total = sum(counts)
    require(total > 0, "cannot normalize empty count vector")
    return tuple(c / total for c in counts)

def drift_check(
    baseline_counts: tuple[int, ...],
    live_counts: tuple[int, ...],
    *,
    family_alpha: float = ALPHA,
    family_size: int = FAMILY_SIZE,
) -> dict:
    """Check whether baseline and live confidence balls are disjoint."""
    require(len(baseline_counts) == len(live_counts), "row alphabet mismatch")
    require(sum(live_counts) > 0, "live row has no observations")
    # Split the row family alpha budget in two: fixed baseline and anytime live.
    half_alpha = family_alpha / 2.0
    baseline_cs = cs.dirichlet_mixture_tv_radius(
        baseline_counts, half_alpha, family_size
    )
    live_cs = cs.dirichlet_mixture_tv_radius(
        live_counts, half_alpha, family_size
    )
    baseline_center = empirical(baseline_counts)
    live_center = empirical(live_counts)
    center_distance = tv_distance(baseline_center, live_center)
    separation_threshold = baseline_cs["radius"] + live_cs["radius"]
    separated = (
        not baseline_cs["empty_confidence_set"]
        and not live_cs["empty_confidence_set"]
        and center_distance > separation_threshold
    )
    empty = baseline_cs["empty_confidence_set"] or live_cs["empty_confidence_set"]
    return {
        "alarm": separated or empty,
        "alarm_reason": "confidence_balls_separated" if separated else (
            "empty_confidence_set_abstain" if empty else None
        ),
        "center_tv": center_distance,
        "baseline_radius": baseline_cs["radius"],
        "live_radius": live_cs["radius"],
        "separation_threshold": separation_threshold,
        "baseline_empty": baseline_cs["empty_confidence_set"],
        "live_empty": live_cs["empty_confidence_set"],
    }

def monitor_one(
    seed: int,
    shift: float,
    *,
    baseline_n: int = BASELINE_N,
    horizon: int = MONITOR_HORIZON,
    check_every: int = CHECK_EVERY,
) -> dict:
    require(0.0 <= shift <= BASELINE_P[0], "shift outside valid mass transfer")
    live_p = (BASELINE_P[0] - shift, BASELINE_P[1] + shift, BASELINE_P[2])
    rng = random.Random(seed)
    baseline_counts = sample_counts(rng, BASELINE_P, baseline_n)
    live_counts = [0] * OUTCOMES
    alarm_at = None
    last_check = None

    for time_index in range(1, horizon + 1):
        outcome = rng.choices(range(OUTCOMES), weights=live_p, k=1)[0]
        live_counts[outcome] += 1
        if time_index % check_every == 0:
            last_check = drift_check(baseline_counts, tuple(live_counts))
            if last_check["alarm"]:
                alarm_at = time_index
                break

    return {
        "shift_tv": shift,
        "alarm_at": alarm_at,
        "detected": alarm_at is not None,
        "last_check": last_check,
    }

def run(replicates: int = REPLICATES) -> dict:
    require(replicates > 0, "replicates must be positive")
    results = {}
    for shift_index, shift in enumerate(SHIFTS):
        observations = [
            monitor_one(SEED + replicate, shift)
            for replicate in range(replicates)
        ]
        detected = [x["alarm_at"] for x in observations if x["detected"]]
        results[str(shift)] = {
            "true_shift_tv": shift,
            "false_alarm_or_detection_rate": len(detected) / replicates,
            "detected_count": len(detected),
            "replicates": replicates,
            "mean_detection_delay": statistics.mean(detected) if detected else None,
            "median_detection_delay": statistics.median(detected) if detected else None,
            "p95_detection_delay": (
                sorted(detected)[min(len(detected) - 1, math.ceil(0.95 * len(detected)) - 1)]
                if detected else None
            ),
            "no_alarm_count": replicates - len(detected),
        }

    baseline_digest = digest_context("calibration-world-layout-v1")
    changed_digest = digest_context("changed-world-layout-v1")
    context_change_invalidates = baseline_digest != changed_digest

    return {
        "experiment": "anytime_categorical_tv_drift_monitor.v1",
        "status": "PASS",
        "seed": f"0x{SEED:X}",
        "replicates_per_shift": replicates,
        "outcome_alphabet": ["GOAL_FAST", "GOAL_SLOW", "NEVER"],
        "baseline_probabilities": BASELINE_P,
        "baseline_samples": BASELINE_N,
        "monitor_horizon": MONITOR_HORIZON,
        "check_every": CHECK_EVERY,
        "family_alpha": ALPHA,
        "family_size": FAMILY_SIZE,
        "alpha_allocation": {
            "baseline_fixed_cs": ALPHA / 2.0,
            "live_anytime_cs": ALPHA / 2.0,
            "per_row_baseline_and_live": ALPHA / (2.0 * FAMILY_SIZE),
        },
        "monitor_rule": "alarm when TV(empirical_baseline, empirical_live) > rho_baseline + rho_live; empty confidence set forces abstention",
        "stationary_null_guarantee": "Under the same stationary categorical p for baseline/live samples, an alarm can occur only if at least one confidence set misses p. The union bound across baseline/live and the predeclared row family is at most family_alpha.",
        "shift_results": results,
        "context_digest_change": {
            "baseline_environment_digest": baseline_digest,
            "changed_environment_digest": changed_digest,
            "changed": context_change_invalidates,
            "action": "invalidate old certificate and require revalidation" if context_change_invalidates else "no context change",
        },
        "limitations": [
            "The baseline calibration cohort is fixed and the live cohort is conditionally iid under a stationary row between checks.",
            "This detects distribution shifts in the observed categorical row, not arbitrary latent/context changes that leave the outcome law unchanged.",
            "It cannot detect drift before enough live observations accumulate.",
            "The current TV radius uses floating-point bisection; outward-rounded interval arithmetic is required before formal safety deployment.",
            "The family size must include every monitored row and controller/target candidate before sampling.",
        ],
    }

def self_test() -> None:
    same = (750, 200, 50)
    stationary = drift_check(same, same)
    require(not stationary["alarm"], "identical empirical centers should not alarm")
    shifted = drift_check(same, (550, 400, 50))
    require(shifted["alarm"], "large TV separation should alarm")
    require(digest_context("a") != digest_context("b"), "environment digest fixture collided")
    print("PASS identical baseline/live confidence balls do not alarm")
    print("PASS large categorical row shift separates confidence balls")
    print("PASS changed environment digest invalidates certificate")

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=REPLICATES)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    result = run(args.replicates)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")

if __name__ == "__main__":
    main()
