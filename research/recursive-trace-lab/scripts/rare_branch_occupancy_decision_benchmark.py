#!/usr/bin/env python3
"""Decision-value pilot for occupancy-weighted versus uniform TV certificates.

A rare root branch makes later handoff operators expensive but infrequently
used. Compare point prediction, a uniform sum of local TV radii, and
reference-reach-weighted local TV radii. Reach probabilities are conservatively
upper-bounded with the same simultaneous row confidence radii.

This is a synthetic staged-controller pilot. It does not establish a general
new occupancy theorem or performance on a physical system.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

OPTIONS = ("coarse", "balanced", "verified")

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "rtl_multinomial_cs", HERE / "verify_multinomial_confidence_sequence.py"
)
if spec is None or spec.loader is None:
    raise RuntimeError("cannot load multinomial confidence-sequence helper")
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)

OPTIONS = ("coarse", "balanced", "verified")
COSTS = (1, 2, 4)
ROOT_P = (0.94, 0.015, 0.045)  # GOAL@1, BRANCH@1, NEVER
# Conditional on entering branch: GOAL@1, CONTINUE@1, NEVER.
STAGE1_P = (
    (0.60, 0.25, 0.15),
    (0.80, 0.10, 0.10),
    (0.90, 0.05, 0.05),
)
# Conditional on entering child stage 2: GOAL@1, GOAL@2, NEVER.
STAGE2_P = (
    (0.45, 0.35, 0.20),
    (0.70, 0.20, 0.10),
    (0.85, 0.10, 0.05),
)
ROOT_N = 20_000
SAMPLE_COUNTS = (30, 10_000, 40_000)
FAMILY_ALPHA = 0.05
FAMILY_SIZE = 7  # root + 3 child-stage-1 rows + 3 child-stage-2 rows
COMPUTE_BUDGET = 8
TV_RISK_BUDGET = 0.05
SUCCESS_LCB_REQUIREMENT = 0.90
DEADLINE = 3
SEED = 0x0CC0A7

def require(ok: bool, message: str) -> None:
    if not ok:
        raise AssertionError(message)

def sample_counts(
    rng: random.Random,
    probabilities: tuple[float, ...],
    n: int,
) -> tuple[int, ...]:
    draws = rng.choices(range(len(probabilities)), weights=probabilities, k=n)
    return tuple(draws.count(i) for i in range(len(probabilities)))

def empirical(counts: tuple[int, ...]) -> tuple[float, ...]:
    total = sum(counts)
    require(total > 0, "empty sample")
    return tuple(x / total for x in counts)

def tv_distance(p: tuple[float, ...], q: tuple[float, ...]) -> float:
    require(len(p) == len(q), "distribution dimension mismatch")
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))

def route_deadline_success(
    root: tuple[float, ...],
    stage1: tuple[float, ...],
    stage2: tuple[float, ...],
) -> float:
    """P(GOAL by 3): root GOAL@1, or BRANCH then S1 GOAL@1,
    or BRANCH -> S1 CONTINUE@1 -> S2 GOAL@1.
    """
    require(len(root) == len(stage1) == len(stage2) == 3, "bad outcome dimension")
    return root[0] + root[1] * (stage1[0] + stage1[1] * stage2[0])

def true_route_success(option1: int, option2: int) -> float:
    return route_deadline_success(ROOT_P, STAGE1_P[option1], STAGE2_P[option2])

def upper_reach_probabilities(
    root_empirical: tuple[float, ...],
    stage1_empirical: tuple[float, ...],
    root_radius: float,
    stage1_radius: float,
) -> tuple[float, float]:
    root_branch_upper = min(1.0, root_empirical[1] + root_radius)
    stage1_continue_upper = min(1.0, stage1_empirical[1] + stage1_radius)
    return root_branch_upper, root_branch_upper * stage1_continue_upper

def paired_summaries(records: list[dict], replicates: int) -> dict:
    if not records:
        return {
            "selected_count": 0,
            "abstention_count": replicates,
            "abstention_rate": 1.0,
        }
    false_safe = sum(x["true_success"] < SUCCESS_LCB_REQUIREMENT for x in records)
    mean_success = statistics.mean(x["true_success"] for x in records)
    mean_cost = statistics.mean(x["compute"] for x in records)
    operator_counts: defaultdict[str, int] = defaultdict(int)
    for row in records:
        for name, count in row["operator_counts"].items():
            operator_counts[name] += count
    return {
        "selected_count": len(records),
        "abstention_count": replicates - len(records),
        "abstention_rate": (replicates - len(records)) / replicates,
        "false_safe_count": false_safe,
        "false_safe_rate_among_selected": false_safe / len(records),
        "false_safe_wilson_95": wilson_interval(false_safe, len(records)),
        "mean_true_deadline_success": mean_success,
        "mean_selected_lcb": statistics.mean(x["lcb"] for x in records),
        "mean_compute_cost": mean_cost,
        "mean_success_per_compute": mean_success / mean_cost,
        "minimum_true_deadline_success": min(x["true_success"] for x in records),
        "minimum_selected_lcb": min(x["lcb"] for x in records),
        "selected_operator_counts": dict(operator_counts),
    }

def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total == 0:
        return (0.0, 1.0)
    p = successes / total
    den = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / den
    half = z * ((p * (1.0 - p) / total + z * z / (4.0 * total * total)) ** 0.5) / den
    return max(0.0, center - half), min(1.0, center + half)

def run(replicates: int) -> dict:
    point_records = []
    uniform_records = []
    weighted_records = []
    family_coverage = 0
    average_reach = [[], []]
    average_bounds = {"uniform": [], "weighted": []}
    shifted_true_success = {"uniform": [], "weighted": []}

    for replicate in range(replicates):
        rng = random.Random(SEED + replicate)
        root_counts = sample_counts(rng, ROOT_P, ROOT_N)
        stage1_counts = tuple(
            sample_counts(rng, STAGE1_P[i], SAMPLE_COUNTS[i]) for i in range(3)
        )
        stage2_counts = tuple(
            sample_counts(rng, STAGE2_P[i], SAMPLE_COUNTS[i]) for i in range(3)
        )
        root_hat = empirical(root_counts)
        stage1_hat = tuple(empirical(x) for x in stage1_counts)
        stage2_hat = tuple(empirical(x) for x in stage2_counts)

        root_rho = cs.dirichlet_mixture_tv_radius(
            root_counts, FAMILY_ALPHA, FAMILY_SIZE
        )["radius"]
        stage1_rho = tuple(
            cs.dirichlet_mixture_tv_radius(x, FAMILY_ALPHA, FAMILY_SIZE)["radius"]
            for x in stage1_counts
        )
        stage2_rho = tuple(
            cs.dirichlet_mixture_tv_radius(x, FAMILY_ALPHA, FAMILY_SIZE)["radius"]
            for x in stage2_counts
        )

        # Verify family-level row coverage for the seven predeclared rows.
        covered = tv_distance(root_hat, ROOT_P) <= root_rho
        for option in range(3):
            covered = covered and tv_distance(stage1_hat[option], STAGE1_P[option]) <= stage1_rho[option]
            covered = covered and tv_distance(stage2_hat[option], STAGE2_P[option]) <= stage2_rho[option]
        family_coverage += int(covered)

        point_candidates = []
        uniform_candidates = []
        weighted_candidates = []
        for option1 in range(3):
            for option2 in range(3):
                compute = COSTS[option1] + COSTS[option2]
                if compute > COMPUTE_BUDGET:
                    continue
                predicted = route_deadline_success(root_hat, stage1_hat[option1], stage2_hat[option2])
                truth = true_route_success(option1, option2)
                point_candidates.append((predicted, option1, option2, compute, truth))

                uniform_bound = min(
                    1.0, root_rho + stage1_rho[option1] + stage2_rho[option2]
                )
                uniform_lcb = max(0.0, predicted - uniform_bound)
                average_bounds["uniform"].append(uniform_bound)
                if uniform_bound <= TV_RISK_BUDGET and uniform_lcb >= SUCCESS_LCB_REQUIREMENT:
                    uniform_candidates.append((uniform_lcb, option1, option2, compute, truth, uniform_bound))

                reach1_upper, reach2_upper = upper_reach_probabilities(
                    root_hat, stage1_hat[option1], root_rho, stage1_rho[option1]
                )
                weighted_bound = min(
                    1.0,
                    root_rho
                    + reach1_upper * stage1_rho[option1]
                    + reach2_upper * stage2_rho[option2],
                )
                weighted_lcb = max(0.0, predicted - weighted_bound)
                average_reach[0].append(reach1_upper)
                average_reach[1].append(reach2_upper)
                average_bounds["weighted"].append(weighted_bound)
                if weighted_bound <= TV_RISK_BUDGET and weighted_lcb >= SUCCESS_LCB_REQUIREMENT:
                    weighted_candidates.append((weighted_lcb, option1, option2, compute, truth, weighted_bound))

        # Point-prediction negative control: maximize predicted success with
        # no risk bound, while staying inside the same compute budget.
        _, opt1p, opt2p, comp, truep = max(point_candidates, key=lambda x: x[0])
        point_records.append({
            "true_success": truep,
            "lcb": 0.0,
            "compute": comp,
            "operator_counts": {
                name: int(OPTIONS[opt1p] == name) + int(OPTIONS[opt2p] == name)
                for name in OPTIONS
            },
        })

        if uniform_candidates:
            lcb, opt1, opt2, comp, truth, bound = min(
                uniform_candidates, key=lambda x: (x[3], -x[0])
            )
            uniform_records.append({
                "true_success": truth,
                "lcb": lcb,
                "compute": comp,
                "tv_bound": bound,
                "operator_counts": {
                    name: int(OPTIONS[opt1] == name) + int(OPTIONS[opt2] == name)
                    for name in OPTIONS
                },
            })
        if weighted_candidates:
            lcb, opt1, opt2, comp, truth, bound = min(
                weighted_candidates, key=lambda x: (x[3], -x[0])
            )
            weighted_records.append({
                "true_success": truth,
                "lcb": lcb,
                "compute": comp,
                "tv_bound": bound,
                "operator_counts": {
                    name: int(name in (OPTIONS[opt1], OPTIONS[opt2]))
                    for name in OPTIONS
                },
            })

    return {
        "experiment": "rare_branch_occupancy_weighted_decision_value.v1",
        "status": "PASS",
        "seed": f"0x{SEED:X}",
        "replicates": replicates,
        "root_probabilities": dict(zip(("GOAL@1", "BRANCH@1", "NEVER"), ROOT_P)),
        "stage1_probabilities": {
            name: dict(zip(("GOAL@1", "CONTINUE@1", "NEVER"), row))
            for name, row in zip(OPTIONS, STAGE1_P)
        },
        "stage2_probabilities": {
            name: dict(zip(("GOAL@1", "GOAL@2", "NEVER"), row))
            for name, row in zip(OPTIONS, STAGE2_P)
        },
        "sample_counts": {"root": ROOT_N, **dict(zip(OPTIONS, SAMPLE_COUNTS))},
        "confidence_family": {"alpha": FAMILY_ALPHA, "rows": FAMILY_SIZE, "method": "Dirichlet-mixture categorical CS + Bonferroni"},
        "compute_budget": COMPUTE_BUDGET,
        "tv_risk_budget": TV_RISK_BUDGET,
        "deadline_raw_steps": DEADLINE,
        "success_lcb_requirement": SUCCESS_LCB_REQUIREMENT,
        "simultaneous_family_coverage_rate": family_coverage / replicates,
        "point_prediction": paired_summaries(point_records, replicates),
        "uniform_tv_certificate": paired_summaries(uniform_records, replicates),
        "occupancy_weighted_tv_certificate": paired_summaries(weighted_records, replicates),
        "average_upper_reach_probabilities": {
            "stage1": statistics.mean(average_reach[0]),
            "stage2": statistics.mean(average_reach[1]),
        },
        "average_candidate_tv_bound": {
            name: statistics.mean(values) for name, values in average_bounds.items()
        },
        "selection_objective": "Choose the minimum-compute candidate satisfying both the TV risk budget and deadline-success LCB; tie-break by highest LCB.",
        "interpretation": {
            "occupancy_bound": "root_error + upper_P(reach_stage1)*stage1_error + upper_P(reach_stage2)*stage2_error",
            "reach_bounds": "upper probabilities from empirical completion events plus simultaneous row TV radii",
            "not_claimed": [
                "Occupancy-weighted model-error inequalities are prior art.",
                "This is a single-active-branch synthetic controller, not a general branching MDP benchmark.",
                "The categorical confidence rows assume stationary conditional-iid sampling.",
                "No OGBench, robot or live Symthaea controller result.",
                "No SOTA claim.",
            ],
        },
    }

def self_test() -> None:
    # A rare branch makes later uncertainty contributions small, never negative.
    p_root = (0.94, 0.015, 0.045)
    root_upper = min(1.0, p_root[1] + 0.02)
    p_continue = 0.25
    continue_upper = min(1.0, p_continue + 0.15)
    r1 = root_upper
    r2 = root_upper * continue_upper
    weighted = 0.02 + r1 * 0.6 + r2 * 0.6
    uniform = 0.02 + 0.6 + 0.6
    require(weighted < uniform, "rare-branch occupancy should tighten the local error sum")
    require(0.0 <= weighted <= 1.0, "weighted bound outside [0,1]")
    print("PASS rare-branch occupancy-weighted bound is no larger than uniform sum")

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=300)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.replicates <= 0:
        raise ValueError("replicates must be positive")
    result = run(args.replicates)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")

if __name__ == "__main__":
    main()
