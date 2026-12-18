#!/usr/bin/env python3
"""Decision-quality pilot: point estimates vs simultaneous TV-certified handoffs.

The benchmark composes three stochastic handoff stages. Each stage offers
coarse, balanced and verified operators. Independent categorical row samples
are drawn for every stage/operator. A Weissman+Bonferroni family radius covers
all nine candidate rows simultaneously, so post-selection over the 20
compute-feasible sequences is included.

This is a synthetic assurance-value experiment, not an environment benchmark.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

OPTIONS = ("coarse", "balanced", "verified")
SAMPLE_COUNTS = (30, 10_000, 40_000)
COMPUTE_COSTS = (1, 2, 4)
# Each row is [GOAL@1, GOAL@2, NEVER], conditional on entering that stage.
TRUE_ROWS = (
    ((0.83, 0.10, 0.07), (0.87, 0.08, 0.05), (0.90, 0.07, 0.03)),
    ((0.60, 0.12, 0.28), (0.83, 0.11, 0.06), (0.88, 0.08, 0.04)),
    ((0.75, 0.16, 0.09), (0.85, 0.10, 0.05), (0.90, 0.07, 0.03)),
)
DEADLINE = 4
COMPUTE_BUDGET = 8
TV_RISK_BUDGET = 0.05
SUCCESS_LCB_REQUIREMENT = 0.79
FAMILY_ALPHA = 0.05
FAMILY_SIZE = len(TRUE_ROWS) * len(OPTIONS)
OUTCOME_COUNT = 3
SEED = 0xDEC1510

def require(ok: bool, message: str) -> None:
    if not ok:
        raise AssertionError(message)

def weissman_tv_radius(n: int, k: int, family_size: int, alpha: float) -> float:
    """Half the finite-alphabet Weissman L1 radius, Bonferroni-adjusted."""
    require(n > 0 and k >= 2 and family_size > 0 and 0.0 < alpha < 1.0,
            "invalid Weissman parameters")
    value = math.sqrt(math.log(((2 ** k) - 2) * family_size / alpha) / (2.0 * n))
    return min(1.0, math.nextafter(value + 1e-12, math.inf))

TV_RADII = tuple(
    weissman_tv_radius(n, OUTCOME_COUNT, FAMILY_SIZE, FAMILY_ALPHA)
    for n in SAMPLE_COUNTS
)

def sample_categorical(rng: random.Random, probabilities: tuple[float, ...], n: int) -> tuple[float, ...]:
    draws = rng.choices((0, 1, 2), weights=probabilities, k=n)
    counts = (draws.count(0), draws.count(1), draws.count(2))
    return tuple(count / n for count in counts)

def compose_deadline_success(
    sequence: tuple[int, ...],
    rows: tuple[tuple[tuple[float, float, float], ...], ...],
    deadline: int = DEADLINE,
) -> float:
    """Compose exact-time success mass and absorbing NEVER mass."""
    elapsed: dict[int | None, float] = {0: 1.0}
    for stage_index, option_index in enumerate(sequence):
        fast, slow, never = rows[stage_index][option_index]
        nxt: defaultdict[int | None, float] = defaultdict(float)
        for t, mass in elapsed.items():
            if t is None:
                nxt[None] += mass
            else:
                nxt[t + 1] += mass * fast
                nxt[t + 2] += mass * slow
                nxt[None] += mass * never
        elapsed = dict(nxt)
    return sum(mass for t, mass in elapsed.items() if t is not None and t <= deadline)

def route_tv_budget(sequence: tuple[int, ...]) -> float:
    # For compatible sequential kernels, full joint output-law TV is bounded
    # by the sum of per-edge uniform row-TV bounds.
    return min(1.0, sum(TV_RADII[index] for index in sequence))

def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total == 0:
        return (0.0, 1.0)
    p = successes / total
    den = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / den
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / den
    return (max(0.0, center - half), min(1.0, center + half))

def selected_sequence_record(sequence: tuple[int, ...], true_success: float,
                             empirical_success: float, lcb: float | None = None) -> dict:
    return {
        "sequence": [OPTIONS[x] for x in sequence],
        "compute_cost": sum(COMPUTE_COSTS[x] for x in sequence),
        "true_deadline_success": true_success,
        "empirical_deadline_success": empirical_success,
        "certified_lcb": lcb,
        "tv_budget_used": route_tv_budget(sequence),
    }

def run(replicates: int) -> dict:
    sequences = list(itertools.product(range(len(OPTIONS)), repeat=len(TRUE_ROWS)))
    compute_feasible = [
        seq for seq in sequences
        if sum(COMPUTE_COSTS[x] for x in seq) <= COMPUTE_BUDGET
    ]
    risk_and_compute_feasible = [
        seq for seq in compute_feasible
        if route_tv_budget(seq) <= TV_RISK_BUDGET
    ]
    require(len(compute_feasible) == 20, "unexpected compute-feasible sequence count")
    require(set(risk_and_compute_feasible) == {(1, 1, 2), (1, 2, 1), (2, 1, 1)},
            "unexpected risk-feasible sequence set")

    oracle = max(risk_and_compute_feasible,
                 key=lambda seq: compose_deadline_success(seq, TRUE_ROWS))
    oracle_success = compose_deadline_success(oracle, TRUE_ROWS)

    point_records = []
    certified_records = []
    family_coverage_count = 0
    selected_options: defaultdict[str, int] = defaultdict(int)
    for seed_index in range(replicates):
        rng = random.Random(SEED + seed_index)
        empirical_rows = tuple(
            tuple(sample_categorical(rng, TRUE_ROWS[stage][option], SAMPLE_COUNTS[option])
                  for option in range(len(OPTIONS)))
            for stage in range(len(TRUE_ROWS))
        )
        empirical_route = {
            seq: compose_deadline_success(seq, empirical_rows)
            for seq in compute_feasible
        }

        # Baseline: point-estimate sequence selection, with no correction for
        # selecting among 9 noisy rows and 20 feasible sequences.
        point_sequence = max(compute_feasible, key=lambda seq: empirical_route[seq])
        point_true = compose_deadline_success(point_sequence, TRUE_ROWS)
        point_records.append({
            "sequence": point_sequence,
            "true": point_true,
            "empirical": empirical_route[point_sequence],
            "compute": sum(COMPUTE_COSTS[x] for x in point_sequence),
        })

        # Simultaneous coverage is over all nine candidate rows, before
        # sequence selection. This is what makes post-selection valid.
        covered = True
        for stage in range(len(TRUE_ROWS)):
            for option in range(len(OPTIONS)):
                empirical = empirical_rows[stage][option]
                tv = 0.5 * sum(abs(empirical[j] - TRUE_ROWS[stage][option][j])
                               for j in range(OUTCOME_COUNT))
                if tv > TV_RADII[option]:
                    covered = False
        family_coverage_count += int(covered)

        candidates = []
        for seq in risk_and_compute_feasible:
            lcb = max(0.0, empirical_route[seq] - route_tv_budget(seq))
            if lcb >= SUCCESS_LCB_REQUIREMENT:
                candidates.append((lcb, seq))
        require(bool(candidates), f"certified selector abstained at replicate {seed_index}")
        certified_lcb, certified_sequence = max(candidates, key=lambda item: item[0])
        cert_true = compose_deadline_success(certified_sequence, TRUE_ROWS)
        certified_records.append({
            "sequence": certified_sequence,
            "true": cert_true,
            "empirical": empirical_route[certified_sequence],
            "lcb": certified_lcb,
            "compute": sum(COMPUTE_COSTS[x] for x in certified_sequence),
        })
        for idx in certified_sequence:
            selected_options[OPTIONS[idx]] += 1

    point_false_safe = sum(row["true"] < SUCCESS_LCB_REQUIREMENT for row in point_records)
    certified_false_safe = sum(row["true"] < SUCCESS_LCB_REQUIREMENT for row in certified_records)
    point_cost = statistics.mean(row["compute"] for row in point_records)
    cert_cost = statistics.mean(row["compute"] for row in certified_records)
    point_success = statistics.mean(row["true"] for row in point_records)
    cert_success = statistics.mean(row["true"] for row in certified_records)
    point_empirical = statistics.mean(row["empirical"] for row in point_records)
    cert_lcb = statistics.mean(row["lcb"] for row in certified_records)

    # Deliberate assumption-violation negative control: move 0.06 mass from
    # eventual success into NEVER in every stage after certificates were fit.
    # The old statistical receipts are stale and must not be reused.
    shifted_rows = tuple(
        tuple((fast - 0.04, slow - 0.02, never + 0.06) for fast, slow, never in stage)
        for stage in TRUE_ROWS
    )
    calibrated_environment_digest = hashlib.sha256(b"rtl-pilot-environment:baseline-v1").hexdigest()
    shifted_environment_digest = hashlib.sha256(b"rtl-pilot-environment:shifted-v1").hexdigest()
    context_identity_changed = calibrated_environment_digest != shifted_environment_digest
    shifted_selected = [
        compose_deadline_success(row["sequence"], shifted_rows)
        for row in certified_records
    ]
    stale_shift_false_safe = sum(
        value < SUCCESS_LCB_REQUIREMENT for value in shifted_selected
    )

    return {
        "experiment": "decision_value_of_simultaneous_tv_certificates.v1",
        "status": "PASS",
        "seed": f"0x{SEED:X}",
        "replicates": replicates,
        "stages": len(TRUE_ROWS),
        "candidate_rows": FAMILY_SIZE,
        "outcome_alphabet": ["GOAL@1", "GOAL@2", "NEVER"],
        "deadline_raw_steps": DEADLINE,
        "compute_budget": COMPUTE_BUDGET,
        "tv_risk_budget": TV_RISK_BUDGET,
        "success_lcb_requirement": SUCCESS_LCB_REQUIREMENT,
        "family_wise_alpha": FAMILY_ALPHA,
        "family_size": FAMILY_SIZE,
        "sample_counts_by_operator": dict(zip(OPTIONS, SAMPLE_COUNTS)),
        "weissman_tv_radii_by_operator": dict(zip(OPTIONS, TV_RADII)),
        "compute_feasible_sequences": len(compute_feasible),
        "risk_and_compute_feasible_sequences": [
            [OPTIONS[x] for x in seq] for seq in risk_and_compute_feasible
        ],
        "oracle_best_certifiable_sequence": [OPTIONS[x] for x in oracle],
        "oracle_true_deadline_success": oracle_success,
        "point_estimate": {
            "mean_true_deadline_success": point_success,
            "mean_predicted_deadline_success": point_empirical,
            "false_safe_count": point_false_safe,
            "false_safe_rate": point_false_safe / replicates,
            "false_safe_wilson_95": wilson_interval(point_false_safe, replicates),
            "mean_compute_cost": point_cost,
            "mean_success_per_compute": point_success / point_cost,
            "minimum_true_deadline_success": min(row["true"] for row in point_records),
        },
        "simultaneous_tv_certified": {
            "mean_true_deadline_success": cert_success,
            "mean_empirical_lcb": cert_lcb,
            "false_safe_count": certified_false_safe,
            "false_safe_rate": certified_false_safe / replicates,
            "false_safe_wilson_95": wilson_interval(certified_false_safe, replicates),
            "mean_compute_cost": cert_cost,
            "mean_success_per_compute": cert_success / cert_cost,
            "minimum_true_deadline_success": min(row["true"] for row in certified_records),
            "minimum_selected_lcb": min(row["lcb"] for row in certified_records),
            "selected_operator_counts": dict(selected_options),
            "simultaneous_family_coverage_rate": family_coverage_count / replicates,
            "simultaneous_family_coverage_count": family_coverage_count,
        },
        "assumption_violation_negative_control": {
            "shift": "each stage transfers 0.04 from GOAL@1 and 0.02 from GOAL@2 into NEVER",
            "calibrated_environment_digest": calibrated_environment_digest,
            "shifted_environment_digest": shifted_environment_digest,
            "context_identity_changed": context_identity_changed,
            "stale_certificate_reuse_permitted": False if context_identity_changed else None,
            "revalidation_required": context_identity_changed,
            "true_deadline_success_range_after_shift": [
                min(shifted_selected), max(shifted_selected)
            ],
            "stale_certificate_false_safe_count": stale_shift_false_safe,
            "stale_certificate_false_safe_rate": stale_shift_false_safe / replicates,
            "interpretation": "A certificate is conditional on its sampling law/context. The old iid receipt does not cover deployment shift; runtime drift detection or revalidation is required.",
        },
        "interpretation": {
            "point_baseline": "Select the highest empirical deadline-success sequence among compute-feasible candidates; no post-selection correction.",
            "certified_method": "Require the simultaneous family-wise Weissman TV radius for all 9 candidate rows, compose the three selected TV radii, enforce compute and TV budgets, and require the final deadline-success LCB threshold.",
            "guarantee_scope": "Finite categorical rows sampled independently and identically within each stage/operator row; all nine candidate rows are covered before post-selection.",
            "not_claimed": [
                "No real robot, OGBench or live Symthaea policy result.",
                "No validity under adaptive/dependent samples or deployment distribution shift.",
                "No proof that the supplied transition rows match a production controller.",
                "No SOTA superiority claim from this synthetic experiment.",
            ],
        },
    }

def self_test() -> None:
    require(abs(weissman_tv_radius(10_000, 3, 9, 0.05) - 0.018687852097175675) < 1e-12,
            "incorrect simultaneous Weissman radius")
    require(abs(compose_deadline_success((1, 1, 2), TRUE_ROWS) - 0.846327) < 1e-12,
            "ground-truth route oracle changed")
    require(len([s for s in itertools.product(range(3), repeat=3)
                 if sum(COMPUTE_COSTS[x] for x in s) <= COMPUTE_BUDGET]) == 20,
            "compute-feasible sequence count changed")
    print("PASS exact Weissman radius and 3-stage route law fixture")
    print("PASS absorbing NEVER composition and raw-time deadline")
    print("PASS 20 compute-feasible sequences; three risk-budget-feasible sequences")

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=300)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    require(args.replicates > 0, "replicates must be positive")
    result = run(args.replicates)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")

if __name__ == "__main__":
    main()
