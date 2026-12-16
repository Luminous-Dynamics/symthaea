#!/usr/bin/env python3
"""Independent SciPy/HiGHS oracle for the Rust 3-source/3-outcome fixture.

This checks a fixed deterministic policy over the 27-cell joint signal space.
For each hidden state it maximizes expected loss over every joint distribution
consistent with the three declared categorical source marginals.
"""
from __future__ import annotations

import itertools
import json

import numpy as np
from scipy.optimize import linprog

STATES = ("s0", "s1")
PRIOR = {"s0": 0.4, "s1": 0.6}
SOURCE_MARGINALS = {
    "s0": (
        np.array([0.2, 0.5, 0.3]),
        np.array([0.3, 0.3, 0.4]),
        np.array([0.4, 0.2, 0.4]),
    ),
    "s1": (
        np.array([0.4, 0.2, 0.4]),
        np.array([0.1, 0.6, 0.3]),
        np.array([0.3, 0.3, 0.4]),
    ),
}
PROFILES = tuple(itertools.product(range(3), repeat=3))
ACTIONS = tuple("x" if index % 3 == 0 else "y" for index in range(27))
LOSSES = {
    "x": {"s0": 0.0, "s1": 1.0},
    "y": {"s0": 1.0, "s1": 0.0},
}


def solve_state(state: str) -> dict[str, object]:
    rows = [np.ones(len(PROFILES), dtype=float)]
    rhs = [1.0]
    for source_index, marginal in enumerate(SOURCE_MARGINALS[state]):
        # Omit the final outcome: it follows from normalization and the first
        # two category constraints for this source.
        for outcome_index in range(2):
            rows.append(
                np.array(
                    [
                        1.0 if profile[source_index] == outcome_index else 0.0
                        for profile in PROFILES
                    ],
                    dtype=float,
                )
            )
            rhs.append(float(marginal[outcome_index]))

    objective = np.array(
        [LOSSES[action][state] for action in ACTIONS], dtype=float
    )
    result = linprog(
        -objective,
        A_eq=np.asarray(rows),
        b_eq=np.asarray(rhs),
        bounds=[(0.0, None)] * len(PROFILES),
        method="highs",
    )
    if not result.success or result.x is None:
        raise RuntimeError(f"HiGHS failed for state {state}: {result.message}")

    # Re-check every marginal, including the omitted last outcome.
    witness = result.x
    max_residual = abs(float(witness.sum()) - 1.0)
    for source_index, marginal in enumerate(SOURCE_MARGINALS[state]):
        for outcome_index in range(3):
            observed = sum(
                probability
                for profile, probability in zip(PROFILES, witness)
                if profile[source_index] == outcome_index
            )
            max_residual = max(
                max_residual, abs(observed - float(marginal[outcome_index]))
            )

    return {
        "state_id": state,
        "worst_case_expected_loss": float(-result.fun),
        "witness_sum": float(witness.sum()),
        "max_marginal_residual": max_residual,
        "nonzero_joint_cells": int(np.count_nonzero(witness > 1e-10)),
    }


def main() -> None:
    state_results = [solve_state(state) for state in STATES]
    aggregate = sum(
        PRIOR[result["state_id"]] * result["worst_case_expected_loss"]
        for result in state_results
    )
    print(
        json.dumps(
            {
                "fixture_id": "ORSE-3SOURCE-3OUTCOME-27CELL-SCIPY-ORACLE-V0",
                "method": "scipy.optimize.linprog(method='highs')",
                "joint_profile_order": [
                    f"{a}{b}{c}" for a, b, c in PROFILES
                ],
                "policy": "x iff profile_index % 3 == 0; y otherwise",
                "state_results": state_results,
                "prior_weighted_worst_case_expected_loss": aggregate,
                "claim_ceiling": (
                    "Independent numeric oracle for one fixed small synthetic "
                    "policy. Not a benchmark result or general performance claim."
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
