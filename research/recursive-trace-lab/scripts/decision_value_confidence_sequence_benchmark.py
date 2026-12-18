#!/usr/bin/env python3
"""Compare point, Weissman and Dirichlet-mixture CS decision selection."""
from __future__ import annotations
import argparse
import importlib.util
import json
import random
import statistics
from fractions import Fraction
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent

def load_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load benchmark helper {filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

base = load_script("rtl_decision_base", "decision_value_assurance_benchmark.py")
cs = load_script("rtl_multinomial_cs", "verify_multinomial_confidence_sequence.py")

def sample_counts(rng: random.Random, probabilities: tuple[float, ...], n: int) -> tuple[int, ...]:
    draws = rng.choices(range(len(probabilities)), weights=probabilities, k=n)
    return tuple(draws.count(i) for i in range(len(probabilities)))

def summarize(records: list[dict], replicates: int) -> dict:
    if not records:
        return {
            "selected_count": 0,
            "abstention_count": replicates,
            "abstention_rate": 1.0,
        }
    false_safe = sum(r["true"] < base.SUCCESS_LCB_REQUIREMENT for r in records)
    mean_true = statistics.mean(r["true"] for r in records)
    mean_cost = statistics.mean(r["compute"] for r in records)
    operator_counts: defaultdict[str, int] = defaultdict(int)
    for record in records:
        for name, count in record["operator_counts"].items():
            operator_counts[name] += count
    return {
        "selected_count": len(records),
        "abstention_count": replicates - len(records),
        "abstention_rate": (replicates - len(records)) / replicates,
        "mean_true_deadline_success": mean_true,
        "mean_empirical_lcb": statistics.mean(r["lcb"] for r in records),
        "false_safe_count": false_safe,
        "false_safe_rate_among_selected": false_safe / len(records),
        "false_safe_wilson_95_among_selected": base.wilson_interval(false_safe, len(records)),
        "mean_compute_cost": mean_cost,
        "mean_success_per_compute": mean_true / mean_cost,
        "minimum_true_deadline_success": min(r["true"] for r in records),
        "minimum_selected_lcb": min(r["lcb"] for r in records),
        "selected_operator_counts": dict(operator_counts),
    }

def run(replicates: int) -> dict:
    sequences = list(__import__("itertools").product(
        range(len(base.OPTIONS)), repeat=len(base.TRUE_ROWS)
    ))
    compute_feasible = [
        seq for seq in sequences
        if sum(base.COMPUTE_COSTS[x] for x in seq) <= base.COMPUTE_BUDGET
    ]
    weissman_risk_feasible = [
        seq for seq in compute_feasible
        if base.route_tv_budget(seq) <= base.TV_RISK_BUDGET
    ]
    require_count = len(compute_feasible) == 20
    if not require_count:
        raise AssertionError("unexpected number of compute-feasible sequences")

    point_records = []
    weissman_records = []
    mixture_records = []
    family_coverage = {"weissman": 0, "dirichlet_mixture": 0}
    mixture_abstention_reasons: defaultdict[str, int] = defaultdict(int)
    mean_row_radii = {
        "coarse": [],
        "balanced": [],
        "verified": [],
    }

    shifted_rows = tuple(
        tuple((fast - 0.04, slow - 0.02, never + 0.06)
              for fast, slow, never in stage)
        for stage in base.TRUE_ROWS
    )

    for seed_index in range(replicates):
        rng = random.Random(base.SEED + seed_index)
        observed_counts = tuple(
            tuple(sample_counts(rng, base.TRUE_ROWS[stage][option],
                                base.SAMPLE_COUNTS[option])
                  for option in range(len(base.OPTIONS)))
            for stage in range(len(base.TRUE_ROWS))
        )
        empirical_rows = tuple(
            tuple(tuple(x / sum(row) for x in row) for row in stage)
            for stage in observed_counts
        )
        empirical_route = {
            seq: base.compose_deadline_success(seq, empirical_rows)
            for seq in compute_feasible
        }

        point_sequence = max(compute_feasible, key=lambda seq: empirical_route[seq])
        point_records.append({
            "sequence": point_sequence,
            "true": base.compose_deadline_success(point_sequence, base.TRUE_ROWS),
            "empirical": empirical_route[point_sequence],
            "compute": sum(base.COMPUTE_COSTS[x] for x in point_sequence),
        })

        mixture_radii = tuple(
            tuple(
                cs.dirichlet_mixture_tv_radius(
                    observed_counts[stage][option],
                    base.FAMILY_ALPHA,
                    base.FAMILY_SIZE,
                )["radius"]
                for option in range(len(base.OPTIONS))
            )
            for stage in range(len(base.TRUE_ROWS))
        )
        for option, name in enumerate(base.OPTIONS):
            mean_row_radii[name].append(
                statistics.mean(mixture_radii[stage][option]
                                for stage in range(len(base.TRUE_ROWS)))
            )

        covered_w = True
        covered_m = True
        for stage in range(len(base.TRUE_ROWS)):
            for option in range(len(base.OPTIONS)):
                p_hat = empirical_rows[stage][option]
                p_true = base.TRUE_ROWS[stage][option]
                observed_tv = 0.5 * sum(abs(p_hat[j] - p_true[j])
                                        for j in range(base.OUTCOME_COUNT))
                if observed_tv > base.TV_RADII[option]:
                    covered_w = False
                if observed_tv > mixture_radii[stage][option]:
                    covered_m = False
        family_coverage["weissman"] += int(covered_w)
        family_coverage["dirichlet_mixture"] += int(covered_m)

        weiss_candidates = []
        for sequence in weissman_risk_feasible:
            lcb = max(0.0, empirical_route[sequence] - base.route_tv_budget(sequence))
            if lcb >= base.SUCCESS_LCB_REQUIREMENT:
                weiss_candidates.append((lcb, sequence))
        if weiss_candidates:
            lcb, sequence = max(weiss_candidates, key=lambda item: item[0])
            mixture_records_row = {
                "sequence": sequence,
                "true": base.compose_deadline_success(sequence, base.TRUE_ROWS),
                "empirical": empirical_route[sequence],
                "lcb": lcb,
                "compute": sum(base.COMPUTE_COSTS[x] for x in sequence),
                "operator_counts": dict((name, sequence.count(i))
                                        for i, name in enumerate(base.OPTIONS)),
            }
            weissman_records.append(mixture_records_row)

        mixture_risk_feasible = [
            sequence for sequence in compute_feasible
            if sum(mixture_radii[stage][option]
                   for stage, option in enumerate(sequence)) <= base.TV_RISK_BUDGET
        ]
        mixture_candidates = []
        for sequence in mixture_risk_feasible:
            route_radius = sum(mixture_radii[stage][option]
                               for stage, option in enumerate(sequence))
            lcb = max(0.0, empirical_route[sequence] - route_radius)
            if lcb >= base.SUCCESS_LCB_REQUIREMENT:
                mixture_candidates.append((lcb, sequence))
        if mixture_candidates:
            lcb, sequence = max(mixture_candidates, key=lambda item: item[0])
            mixture_records.append({
                "sequence": sequence,
                "true": base.compose_deadline_success(sequence, base.TRUE_ROWS),
                "empirical": empirical_route[sequence],
                "lcb": lcb,
                "compute": sum(base.COMPUTE_COSTS[x] for x in sequence),
                "operator_counts": dict((name, sequence.count(i))
                                        for i, name in enumerate(base.OPTIONS)),
            })
        else:
            mixture_abstention_reasons[
                "no_sequence_satisfies_risk_and_success_lcb"
            ] += 1

    shifted_weissman = [
        base.compose_deadline_success(r["sequence"], shifted_rows)
        for r in weissman_records
    ]
    shifted_mixture = [
        base.compose_deadline_success(r["sequence"], shifted_rows)
        for r in mixture_records
    ]

    return {
        "experiment": "decision_value_weissman_vs_multinomial_cs.v1",
        "status": "PASS",
        "seed": f"0x{base.SEED:X}",
        "replicates": replicates,
        "sample_counts_by_operator": dict(zip(base.OPTIONS, base.SAMPLE_COUNTS)),
        "deadline_raw_steps": base.DEADLINE,
        "compute_budget": base.COMPUTE_BUDGET,
        "risk_budget": base.TV_RISK_BUDGET,
        "success_lcb_requirement": base.SUCCESS_LCB_REQUIREMENT,
        "family_alpha": base.FAMILY_ALPHA,
        "candidate_row_family_size": base.FAMILY_SIZE,
        "compute_feasible_sequence_count": len(compute_feasible),
        "weissman_risk_feasible_sequence_count": len(weissman_risk_feasible),
        "mean_dirichlet_mixture_tv_radius_by_operator": {
            name: statistics.mean(values) for name, values in mean_row_radii.items()
        },
        "point_estimate": {
            "mean_true_deadline_success": statistics.mean(r["true"] for r in point_records),
            "mean_predicted_deadline_success": statistics.mean(r["empirical"] for r in point_records),
            "false_safe_count": sum(r["true"] < base.SUCCESS_LCB_REQUIREMENT for r in point_records),
            "mean_compute_cost": statistics.mean(r["compute"] for r in point_records),
        },
        "weissman_certified": summarize(weissman_records, replicates),
        "dirichlet_mixture_cs": {
            **summarize(mixture_records, replicates),
            "abstention_reasons": dict(mixture_abstention_reasons),
        },
        "simultaneous_family_coverage": {
            "weissman": family_coverage["weissman"] / replicates,
            "dirichlet_mixture": family_coverage["dirichlet_mixture"] / replicates,
            "replicates": replicates,
        },
        "post_calibration_environment_shift": {
            "shift": "each stage transfers 0.04 from GOAL@1 and 0.02 from GOAL@2 to NEVER",
            "weissman_stale_false_safe_count": sum(
                p < base.SUCCESS_LCB_REQUIREMENT for p in shifted_weissman
            ),
            "weissman_stale_selected_count": len(shifted_weissman),
            "mixture_cs_stale_false_safe_count": sum(
                p < base.SUCCESS_LCB_REQUIREMENT for p in shifted_mixture
            ),
            "mixture_cs_stale_selected_count": len(shifted_mixture),
            "interpretation": "Neither stationary fixed-time nor stationary time-uniform row certificates cover a new environment epoch. Context digest change requires new receipts.",
        },
        "interpretation": {
            "weissman": "Fixed-time simultaneous finite-alphabet row TV confidence bound.",
            "dirichlet_mixture": "Time-uniform Dirichlet-mixture e-process CS; family-wise Bonferroni over nine predeclared rows; conservative TV radius obtained by subset-mass maximization.",
            "not_claimed": [
                "The mixture CS is not uniformly tighter than Weissman.",
                "No claim against Kueffner et al.'s MDP-specific ValueTest/CS methods.",
                "No validity under nonstationary or hidden-history transition rows.",
                "No physical robot, OGBench or live Symthaea controller result.",
            ],
        },
    }

def self_test() -> None:
    base_cs = cs.dirichlet_mixture_tv_radius((50, 0, 0))
    require = base_cs["radius"] > 0 and base_cs["radius"] < 0.5
    if not require:
        raise AssertionError("Dirichlet-mixture TV radius sanity check failed")
    exact = cs.exact_optional_stopping_error(
        (Fraction(1, 2), Fraction(1, 2)),
        base.FAMILY_ALPHA, base.FAMILY_SIZE, 10
    )
    if float(exact) > base.FAMILY_ALPHA / base.FAMILY_SIZE + 1e-12:
        raise AssertionError("exact optional-stopping check exceeded row alpha")
    print("PASS Dirichlet mixture radius and exact optional-stopping fixture")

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
