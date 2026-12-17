#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tiny exact reference benchmark for shared-grammar recovery across worlds.

This is an evaluator/oracle fixture, not a scalable grammar learner and not a
claim about physical ontology. All arithmetic is exact over Fraction values.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterable

Expr = tuple
OPS = ("add", "mul", "neg", "abs")
TERMINALS: tuple[Expr, ...] = (
    ("var", "x"),
    ("var", "y"),
    ("const", Fraction(-1)),
    ("const", Fraction(0)),
    ("const", Fraction(1)),
)
TRAIN_COORDS = (Fraction(-2), Fraction(-1), Fraction(0), Fraction(1), Fraction(2))
HELDOUT_COORDS = (Fraction(-3, 2), Fraction(-1, 2), Fraction(1, 2), Fraction(3, 2))
TRAIN_POINTS = tuple(itertools.product(TRAIN_COORDS, repeat=2))
HELDOUT_POINTS = tuple(itertools.product(HELDOUT_COORDS, repeat=2))


def expr_key(expr: Expr) -> str:
    op = expr[0]
    if op == "var":
        return expr[1]
    if op == "const":
        return str(expr[1])
    if op in ("neg", "abs"):
        return f"{op}({expr_key(expr[1])})"
    return f"{op}({expr_key(expr[1])},{expr_key(expr[2])})"


def eval_expr(expr: Expr, x: Fraction, y: Fraction) -> Fraction:
    op = expr[0]
    if op == "var":
        return x if expr[1] == "x" else y
    if op == "const":
        return expr[1]
    if op == "add":
        return eval_expr(expr[1], x, y) + eval_expr(expr[2], x, y)
    if op == "mul":
        return eval_expr(expr[1], x, y) * eval_expr(expr[2], x, y)
    if op == "neg":
        return -eval_expr(expr[1], x, y)
    if op == "abs":
        return abs(eval_expr(expr[1], x, y))
    raise ValueError(f"unsupported operator: {op}")


def used_ops(expr: Expr) -> frozenset[str]:
    op = expr[0]
    if op in ("var", "const"):
        return frozenset()
    if op in ("neg", "abs"):
        return frozenset((op,)) | used_ops(expr[1])
    return frozenset((op,)) | used_ops(expr[1]) | used_ops(expr[2])


def node_count(expr: Expr) -> int:
    op = expr[0]
    if op in ("var", "const"):
        return 1
    if op in ("neg", "abs"):
        return 1 + node_count(expr[1])
    return 1 + node_count(expr[1]) + node_count(expr[2])


def enumerate_expressions(max_depth: int = 2) -> tuple[Expr, ...]:
    """Enumerate bounded ASTs; commutative children are canonically ordered."""
    if max_depth < 0 or max_depth > 2:
        raise ValueError("max_depth must be in 0..=2 for this reference oracle")
    all_exprs = list(TERMINALS)
    for _depth in range(1, max_depth + 1):
        next_level: list[Expr] = []
        for child in all_exprs:
            next_level.append(("neg", child))
            next_level.append(("abs", child))
        for left, right in itertools.combinations_with_replacement(all_exprs, 2):
            next_level.append(("add", left, right))
            next_level.append(("mul", left, right))
        # Deterministic structural de-duplication.
        seen = {expr_key(e) for e in all_exprs}
        next_level = [e for e in next_level if expr_key(e) not in seen]
        all_exprs.extend(next_level)
    return tuple(sorted(all_exprs, key=lambda e: (node_count(e), expr_key(e))))


def canonical_fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def observations(expr: Expr, points: Iterable[tuple[Fraction, Fraction]]) -> tuple[Fraction, ...]:
    return tuple(eval_expr(expr, x, y) for x, y in points)


def semantic_signature(expr: Expr, points: Iterable[tuple[Fraction, Fraction]]) -> tuple[str, ...]:
    return tuple(canonical_fraction(v) for v in observations(expr, points))


@dataclass(frozen=True)
class World:
    """Evaluator fixture; the generating expression is never passed to inference."""

    world_id: str
    split: str
    truth: Expr
    train_points: tuple[tuple[Fraction, Fraction], ...] = TRAIN_POINTS


@dataclass(frozen=True)
class ObservationTask:
    """Policy-visible data only: no truth expression or evaluator label."""

    world_id: str
    split: str
    points: tuple[tuple[Fraction, Fraction], ...]
    outputs: tuple[Fraction, ...]


@dataclass(frozen=True)
class FitSummary:
    count: int
    distinct_full_domain_behaviors: int
    min_node_count: int | None
    min_cost: int | None
    min_cost_operator_sets: tuple[tuple[str, ...], ...]


def task_from_world(world: World) -> ObservationTask:
    return ObservationTask(
        world_id=world.world_id,
        split=world.split,
        points=world.train_points,
        outputs=observations(world.truth, world.train_points),
    )


def summarize_world_fit(
    task: ObservationTask, candidates: tuple[Expr, ...]
) -> tuple[FitSummary, tuple[Expr, ...]]:
    fitting = tuple(
        expr for expr in candidates
        if observations(expr, task.points) == task.outputs
    )
    full_points = tuple(dict.fromkeys(TRAIN_POINTS + HELDOUT_POINTS))
    signatures = {semantic_signature(expr, full_points) for expr in fitting}
    if not fitting:
        return FitSummary(0, 0, None, None, ()), ()
    scored = [(2 * len(used_ops(expr)) + node_count(expr), expr) for expr in fitting]
    min_cost = min(cost for cost, _ in scored)
    min_exprs = tuple(expr for cost, expr in scored if cost == min_cost)
    op_sets = tuple(sorted({tuple(sorted(used_ops(expr))) for expr in min_exprs}))
    return FitSummary(
        count=len(fitting),
        distinct_full_domain_behaviors=len(signatures),
        min_node_count=min(node_count(expr) for expr in fitting),
        min_cost=min_cost,
        min_cost_operator_sets=op_sets,
    ), fitting


def infer_shared_grammar(
    training_tasks: tuple[ObservationTask, ...], candidates: tuple[Expr, ...]
) -> dict:
    """Exhaustive 2^|OPS| MDL selector; its input type contains observations only."""
    if not training_tasks or any(task.split != "train" for task in training_tasks):
        raise ValueError("grammar induction accepts non-empty train observation tasks only")
    fits: dict[str, tuple[FitSummary, tuple[Expr, ...]]] = {
        task.world_id: summarize_world_fit(task, candidates) for task in training_tasks
    }
    if any(summary.count == 0 for summary, _ in fits.values()):
        return {"status": "candidate_support_failure", "world_fits": _fit_json(fits)}

    # If observations leave multiple semantic functions on this declared finite
    # audit domain, MDL does not license a unique answer: retain ambiguity.
    ambiguous = [
        world_id for world_id, (summary, _) in fits.items()
        if summary.distinct_full_domain_behaviors > 1
    ]
    if ambiguous:
        return {
            "status": "non_identifiable",
            "ambiguous_worlds": ambiguous,
            "world_fits": _fit_json(fits),
        }

    independent_cost = 0
    for summary, _ in fits.values():
        assert summary.min_cost is not None
        independent_cost += summary.min_cost

    grammar_scores = []
    for width in range(len(OPS) + 1):
        for combo in itertools.combinations(OPS, width):
            grammar = frozenset(combo)
            per_world = []
            feasible = True
            for task in training_tasks:
                legal = [
                    expr for expr in fits[task.world_id][1]
                    if used_ops(expr).issubset(grammar)
                ]
                if not legal:
                    feasible = False
                    break
                best_nodes = min(node_count(expr) for expr in legal)
                per_world.append(best_nodes)
            if feasible:
                # Synthetic code length: 2 units per production, 1 per AST node.
                shared_cost = 2 * len(grammar) + sum(per_world)
                grammar_scores.append((shared_cost, tuple(sorted(grammar)), per_world))
    if not grammar_scores:
        return {"status": "no_common_grammar", "world_fits": _fit_json(fits)}

    best_cost = min(row[0] for row in grammar_scores)
    best = [row for row in grammar_scores if row[0] == best_cost]
    best_grammars = sorted({row[1] for row in best})
    savings = independent_cost - best_cost
    if len(best_grammars) > 1:
        status = "ambiguous_minimum_grammar"
    elif savings > 0:
        status = "shared_grammar_compression_advantage"
    else:
        status = "no_shared_grammar_advantage"
    return {
        "status": status,
        "selected_grammars": [list(grammar) for grammar in best_grammars],
        "shared_description_cost": best_cost,
        "independent_description_cost": independent_cost,
        "description_savings": savings,
        "grammar_declaration_cost": 2,
        "program_node_cost": 1.0,
        "world_fits": _fit_json(fits),
        "claim_ceiling": "finite synthetic oracle result; not a real-physics discovery",
    }


def evaluate_heldout_world(
    task: ObservationTask,
    evaluator_truth: Expr,
    grammar: frozenset[str],
    candidates: tuple[Expr, ...],
) -> dict:
    """Evaluate a held-out world; evaluator truth is a separate explicit argument."""
    fitting = tuple(
        expr for expr in candidates
        if used_ops(expr).issubset(grammar)
        and observations(expr, task.points) == task.outputs
    )
    audit_points = tuple(dict.fromkeys(task.points + HELDOUT_POINTS))
    signatures = {semantic_signature(expr, audit_points) for expr in fitting}
    truth_test = observations(evaluator_truth, HELDOUT_POINTS)
    prediction_exact = any(
        observations(expr, HELDOUT_POINTS) == truth_test for expr in fitting
    )
    if not fitting:
        status = "grammar_support_failure"
    elif len(signatures) > 1:
        status = "heldout_world_non_identifiable"
    elif prediction_exact:
        status = "heldout_composition_recovered"
    else:
        status = "heldout_prediction_failure"
    return {
        "world_id": task.world_id,
        "status": status,
        "candidate_count_matching_support": len(fitting),
        "distinct_behaviors_on_support_plus_heldout_domain": len(signatures),
        "heldout_prediction_exact": prediction_exact,
        "support_public_task": public_task(task),
    }


def _fit_json(fits: dict[str, tuple[FitSummary, tuple[Expr, ...]]]) -> dict:
    return {
        world_id: {
            "fitting_expression_count": summary.count,
            "distinct_behaviors_on_declared_finite_audit_domain": (
                summary.distinct_full_domain_behaviors
            ),
            "minimum_node_count": summary.min_node_count,
            "minimum_local_cost": summary.min_cost,
            "minimum_cost_operator_sets": [list(item) for item in summary.min_cost_operator_sets],
        }
        for world_id, (summary, _) in sorted(fits.items())
    }


def public_task(task: ObservationTask) -> dict:
    """Serialize policy-visible observations only; no evaluator truth AST."""
    return {
        "world_id": task.world_id,
        "split": task.split,
        "inputs": [[canonical_fraction(x), canonical_fraction(y)] for x, y in task.points],
        "outputs": [canonical_fraction(value) for value in task.outputs],
    }


def fixtures() -> dict[str, tuple[World, ...]]:
    add = ("add", ("var", "x"), ("var", "y"))
    mul = ("mul", ("var", "x"), ("var", "y"))
    common = (
        World("world-a", "train", add),
        World("world-b", "train", ("add", mul, ("var", "y"))),
        World("world-c", "validation", ("mul", add, add)),
    )
    heterogeneous = (
        World("world-a", "train", add),
        World("world-b", "train", ("abs", ("var", "x"))),
        World("world-c", "validation", mul),
    )
    sparse_points = (
        (Fraction(0), Fraction(0)),
        (Fraction(1), Fraction(0)),
        (Fraction(-1), Fraction(0)),
    )
    nonidentifiable = (
        World("world-ambiguous", "train", mul, sparse_points),
    )
    return {"common": common, "heterogeneous": heterogeneous, "non_identifiable": nonidentifiable}


def run_suite(max_depth: int = 2) -> dict:
    candidates = enumerate_expressions(max_depth)
    result = {
        "schema_version": "luminous.shared_grammar_reference.v0.1",
        "synthetic_only": True,
        "truth_lane": "public_known_answer_reference; not sealed",
        "operator_support": list(OPS),
        "max_ast_depth": max_depth,
        "training_input_count_per_world": len(TRAIN_POINTS),
        "heldout_input_count_per_world": len(HELDOUT_POINTS),
        "candidate_expression_count": len(candidates),
        "inference_input_contract": (
            "ObservationTask contains only world ID, split, inputs and outputs"
        ),
        "fixtures": {},
    }
    for name, worlds in fixtures().items():
        training_tasks = tuple(
            task_from_world(world) for world in worlds if world.split == "train"
        )
        heldout_worlds = tuple(world for world in worlds if world.split != "train")
        inferred = infer_shared_grammar(training_tasks, candidates)
        inferred["training_public_tasks"] = [public_task(task) for task in training_tasks]
        selected_grammars = inferred.get("selected_grammars", [])
        if len(selected_grammars) == 1 and heldout_worlds:
            allowed = frozenset(selected_grammars[0])
            inferred["heldout_compositions"] = [
                evaluate_heldout_world(
                    task_from_world(world), world.truth, allowed, candidates
                )
                for world in heldout_worlds
            ]
            inferred["heldout_evaluation_status"] = "evaluated_unique_selected_grammar"
        else:
            inferred["heldout_compositions"] = []
            inferred["heldout_evaluation_status"] = (
                "skipped_ambiguous_grammar"
                if len(selected_grammars) > 1
                else "skipped_no_selected_grammar"
            )
        inferred["claim_ceiling"] = (
            "finite synthetic operator-grammar reference; public evaluator truths; "
            "not a scalable learner or real-physics discovery"
        )
        result["fixtures"][name] = inferred
    return result


def digest_json(data: dict) -> str:
    payload = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = run_suite(args.max_depth)
    result["reference_script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result["result_sha256"] = digest_json(result)
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
