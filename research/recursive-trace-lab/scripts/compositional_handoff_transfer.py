#!/usr/bin/env python3
"""Reproduce RTL compositional handoff-transfer synthetic screening pilot."""
import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean, stdev

ROUTES = {
    "A": ("approach_north", "cross_low", "exit_left"),
    "B": ("approach_north", "cross_high", "exit_right"),
    "C": ("approach_south", "cross_high", "exit_right"),
    "D": ("approach_south", "cross_low", "exit_left"),
}
TRUE = {
    "approach_north": .94, "approach_south": .82,
    "cross_low": .78, "cross_high": .95,
    "exit_left": .50, "exit_right": .94,
}
DEMO = {
    "approach_north": .96, "approach_south": .90,
    "cross_low": .96, "cross_high": .90,
    "exit_left": .90, "exit_right": .90,
}
BUDGETS = (0, 8, 16, 32, 64, 128, 256, 512)


def route_value(route, probs):
    value = 1.0
    for skill in reversed(ROUTES[route]):
        value *= probs[skill]  # backward recursion; failure value is zero
    return value


def sample(route, rng):
    outcomes = []
    for skill in ROUTES[route]:
        ok = rng.random() < TRUE[skill]
        outcomes.append((skill, ok))
        if not ok:
            break
    return len(outcomes) == 3 and all(ok for _, ok in outcomes), outcomes


def beta_mean(success, trials):
    return (success + 1.0) / (trials + 2.0)


def ucb_pick(success, trials, t):
    for route in ROUTES:
        if trials[route] == 0:
            return route
    scores = {
        r: success[r] / trials[r] + math.sqrt(2 * math.log(max(t, 2)) / trials[r])
        for r in ROUTES
    }
    return max(scores, key=scores.get)


def run(seed_count):
    stats = {n: {m: {"best": 0, "success": []} for m in
             ("demo_only", "support_limited_flat", "compositional", "route_ucb")}
             for n in BUDGETS}
    paired = {n: [] for n in BUDGETS}
    recovery = []

    for seed in range(seed_count):
        # Primitive model learns stage-resolved landings on routes A and C only.
        rng = random.Random(0xC04D + seed)
        skills = {s: [0, 0] for s in TRUE}  # success, trials
        flat = {r: [0, 0] for r in ("A", "C")}  # success, trials
        snapshots = {0: ({s: v[:] for s, v in skills.items()},
                         {r: v[:] for r, v in flat.items()})}
        for episode in range(512):
            route = "A" if episode % 2 == 0 else "C"
            flat[route][1] += 1
            won, outcomes = sample(route, rng)
            flat[route][0] += int(won)
            for skill, ok in outcomes:
                skills[skill][1] += 1
                skills[skill][0] += int(ok)
            if episode + 1 in BUDGETS:
                snapshots[episode + 1] = (
                    {s: v[:] for s, v in skills.items()},
                    {r: v[:] for r, v in flat.items()})

        # Route UCB has equal attempt budget but receives terminal outcomes only.
        rng = random.Random(0xBADC0DE + seed)
        ucb_n = {r: 0 for r in ROUTES}
        ucb_s = {r: 0 for r in ROUTES}
        ucb_snap = {0: (dict(ucb_n), dict(ucb_s))}
        for episode in range(512):
            route = ucb_pick(ucb_s, ucb_n, episode + 1)
            won, _ = sample(route, rng)
            ucb_n[route] += 1
            ucb_s[route] += int(won)
            if episode + 1 in BUDGETS:
                ucb_snap[episode + 1] = (dict(ucb_n), dict(ucb_s))

        for budget in BUDGETS:
            skill_data, flat_data = snapshots[budget]
            skill_p = {s: beta_mean(v[0], v[1]) for s, v in skill_data.items()}
            flat_p = {r: beta_mean(v[0], v[1]) for r, v in flat_data.items()}
            un, us = ucb_snap[budget]
            ucb_p = {r: us[r] / un[r] if un[r] else -1.0 for r in ROUTES}
            choices = {
                "demo_only": max(ROUTES, key=lambda r: route_value(r, DEMO)),
                "support_limited_flat": max(flat_p, key=flat_p.get),
                "compositional": max(ROUTES, key=lambda r: route_value(r, skill_p)),
                "route_ucb": max(ROUTES, key=ucb_p.get),
            }
            for method, chosen in choices.items():
                item = stats[budget][method]
                item["best"] += int(chosen == "B")
                item["success"].append(route_value(chosen, TRUE))
            paired[budget].append(
                route_value(choices["compositional"], TRUE)
                - route_value(choices["route_ucb"], TRUE))

        # Conservative checkpoint recovery: choose B now and at every later budget.
        for ix, budget in enumerate(BUDGETS):
            later = []
            for n in BUDGETS[ix:]:
                sd, _ = snapshots[n]
                ps = {s: beta_mean(v[0], v[1]) for s, v in sd.items()}
                later.append(max(ROUTES, key=lambda r: route_value(r, ps)))
            if later and all(r == "B" for r in later):
                recovery.append(budget)
                break

    summary = {
        "seed_count": seed_count,
        "true_route_success": {r: route_value(r, TRUE) for r in ROUTES},
        "demonstrator_route_success": {r: route_value(r, DEMO) for r in ROUTES},
        "demo_only_route": max(ROUTES, key=lambda r: route_value(r, DEMO)),
        "deployment_oracle_route": max(ROUTES, key=lambda r: route_value(r, TRUE)),
        "training_routes": ["A", "C"],
        "held_out_compositions": ["B", "D"],
        "checkpoints": [],
        "compositional_recovery_median": sorted(recovery)[len(recovery)//2] if recovery else None,
    }
    for n in BUDGETS:
        item = {"practice_episodes": n}
        for method, values in stats[n].items():
            item[method + "_selects_B_rate"] = values["best"] / seed_count
            item[method + "_mean_true_success"] = mean(values["success"])
        diffs = paired[n]
        se = stdev(diffs) / math.sqrt(seed_count) if seed_count > 1 else 0.0
        item["compositional_minus_ucb_pp"] = 100 * mean(diffs)
        item["compositional_minus_ucb_ci95_pp"] = [
            100 * (mean(diffs) - 1.96 * se),
            100 * (mean(diffs) + 1.96 * se),
        ]
        summary["checkpoints"].append(item)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=500)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    summary = run(args.seeds)
    rendered = json.dumps(summary, indent=2)
    print(rendered)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
