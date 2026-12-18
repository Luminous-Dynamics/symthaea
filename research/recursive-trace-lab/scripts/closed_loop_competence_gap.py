#!/usr/bin/env python3
"""Synthetic closed-loop competence-gap pilot; not a SOTA benchmark."""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from statistics import median

DEMO = {"A": (0.96, 0.90, 0.90), "B": (0.85, 0.83, 0.83)}
DEPLOYED = {"A": (0.93, 0.52, 0.52), "B": (0.88, 0.80, 0.82)}
CHECKPOINTS = (0, 5, 10, 20, 40, 60, 100, 150, 200, 300, 500)
METHODS = ("demonstration_only", "local_landing", "flat_success", "backward_landing")


def product(values):
    out = 1.0
    for value in values:
        out *= value
    return out


def beta_mean(successes, trials):
    return (successes + 1.0) / (trials + 2.0)


def backward_reachability(stage_success):
    """Backward dynamic program with goal value 1 and failure value 0."""
    value = 1.0
    for probability in reversed(stage_success):
        value = probability * value
    return value


def copy_counts(value):
    return {
        "trials": list(value["trials"]),
        "successes": list(value["successes"]),
        "route_trials": value["route_trials"],
        "route_successes": value["route_successes"],
    }


def practice(route, rng, counts):
    """Observe the deployed controller until its first failed landing."""
    complete = True
    for stage, probability in enumerate(DEPLOYED[route]):
        counts["trials"][stage] += 1
        landed = rng.random() < probability
        counts["successes"][stage] += int(landed)
        if not landed:
            complete = False
            break
    return complete


def choose(method, counts):
    if method == "demonstration_only":
        return max(DEMO, key=lambda route: backward_reachability(DEMO[route]))
    if method == "local_landing":
        score = {
            route: beta_mean(counts[route]["successes"][0], counts[route]["trials"][0])
            for route in ("A", "B")
        }
    elif method == "flat_success":
        score = {
            route: beta_mean(counts[route]["route_successes"], counts[route]["route_trials"])
            for route in ("A", "B")
        }
    elif method == "backward_landing":
        score = {}
        for route in ("A", "B"):
            rates = tuple(
                beta_mean(counts[route]["successes"][stage], counts[route]["trials"][stage])
                for stage in range(3)
            )
            score[route] = backward_reachability(rates)
    else:
        raise ValueError(method)
    return max(score, key=score.get)


def predicted_value(method, counts, route):
    if method == "demonstration_only":
        return backward_reachability(DEMO[route])
    if method == "local_landing":
        return beta_mean(counts[route]["successes"][0], counts[route]["trials"][0])
    if method == "flat_success":
        return beta_mean(counts[route]["route_successes"], counts[route]["route_trials"])
    rates = tuple(
        beta_mean(counts[route]["successes"][stage], counts[route]["trials"][stage])
        for stage in range(3)
    )
    return backward_reachability(rates)


def run(seed_count):
    rows, replicate_rows = [], []
    choices_at = {n: {method: 0 for method in METHODS} for n in CHECKPOINTS}
    recovery = {method: [] for method in METHODS}

    for seed in range(seed_count):
        rng = random.Random(0xC105ED + seed)
        counts = {
            route: {
                "trials": [0, 0, 0],
                "successes": [0, 0, 0],
                "route_trials": 0,
                "route_successes": 0,
            }
            for route in ("A", "B")
        }
        snapshots = {0: {route: copy_counts(counts[route]) for route in counts}}
        for episode in range(max(CHECKPOINTS)):
            route = "A" if episode % 2 == 0 else "B"
            current = counts[route]
            current["route_trials"] += 1
            current["route_successes"] += int(practice(route, rng, current))
            if episode + 1 in CHECKPOINTS:
                snapshots[episode + 1] = {
                    r: copy_counts(counts[r]) for r in ("A", "B")
                }

        seed_choices = {}
        for n in CHECKPOINTS:
            sample = snapshots[n]
            for method in METHODS:
                route = choose(method, sample)
                seed_choices[(n, method)] = route
                true_success = product(DEPLOYED[route])
                choices_at[n][method] += int(route == "B")
                rows.append({
                    "seed": seed,
                    "practice_episodes": n,
                    "method": method,
                    "chosen_route": route,
                    "selected_deployed_best_route": route == "B",
                    "predicted_goal_success": predicted_value(method, sample, route),
                    "true_expected_goal_success": true_success,
                    "goal_success_regret_vs_oracle": product(DEPLOYED["B"]) - true_success,
                })

        for n in CHECKPOINTS:
            replicate_rows.append({
                "seed": seed,
                "practice_episodes": n,
                **{f"{method}_route": seed_choices[(n, method)] for method in METHODS},
            })

        for method in METHODS:
            for ix, n in enumerate(CHECKPOINTS):
                if all(seed_choices[(later, method)] == "B" for later in CHECKPOINTS[ix:]):
                    recovery[method].append(n)
                    break

    summary = {
        "seed_count": seed_count,
        "demonstration_route": max(DEMO, key=lambda r: backward_reachability(DEMO[r])),
        "deployment_oracle_route": max(DEPLOYED, key=lambda r: product(DEPLOYED[r])),
        "demonstration_route_success": {r: product(DEMO[r]) for r in DEMO},
        "deployed_route_success": {r: product(DEPLOYED[r]) for r in DEPLOYED},
        "checkpoints": [],
        "recovery": {},
    }
    for n in CHECKPOINTS:
        item = {"practice_episodes": n}
        for method in METHODS:
            values = [r["true_expected_goal_success"] for r in rows
                      if r["practice_episodes"] == n and r["method"] == method]
            item[f"{method}_selects_B_rate"] = choices_at[n][method] / seed_count
            item[f"{method}_mean_true_success"] = sum(values) / seed_count
        summary["checkpoints"].append(item)
    for method, values in recovery.items():
        summary["recovery"][method] = {
            "median_practice_episodes": median(values) if values else None,
            "recovered_replicates": len(values),
            "recovery_fraction": len(values) / seed_count,
        }
    return rows, replicate_rows, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=300)
    parser.add_argument("--out", type=Path, default=Path("rtl-pilot-results"))
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    rows, replicate_rows, summary = run(args.seeds)
    with (args.out / "closed_loop_competence_gap.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (args.out / "closed_loop_competence_gap_replicates.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(replicate_rows[0]))
        writer.writeheader()
        writer.writerows(replicate_rows)
    (args.out / "closed_loop_competence_gap_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
