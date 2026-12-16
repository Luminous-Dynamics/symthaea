#!/usr/bin/env python3
"""Independent two-binary-source oracle and frozen F3 fixture generator.

Requires Python 3, NumPy, and SciPy. This is a research reference script,
not production Rust code. It evaluates robust expected loss under arbitrary
state-conditional dependence consistent with two Bernoulli source marginals.
The 2x2 transportation polytope has a closed-form Frechet interval; the
frozen fixture is additionally checked with SciPy/HiGHS linear programming.
"""
from __future__ import annotations

import itertools
import json

import numpy as np
from scipy.optimize import linprog

SEED = 14437
SWEEP_CASES = 1000
JOINT_POLICIES = tuple(itertools.product(range(3), repeat=4))
SIGNAL_PROFILES = ((0, 0), (0, 1), (1, 0), (1, 1))


def robust_loss_frechet(
    policy: tuple[int, ...],
    prior: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    loss: np.ndarray,
) -> float:
    """Exact worst-case loss using the Frechet interval for q(A=1,B=1)."""
    total = 0.0
    for state in range(3):
        lower = max(0.0, float(p_a[state] + p_b[state] - 1.0))
        upper = min(float(p_a[state]), float(p_b[state]))
        endpoint_losses = []
        for q11 in (lower, upper):
            q = (
                1.0 - p_a[state] - p_b[state] + q11,
                p_b[state] - q11,
                p_a[state] - q11,
                q11,
            )
            endpoint_losses.append(
                sum(q[index] * loss[policy[index], state] for index in range(4))
            )
        total += float(prior[state]) * max(endpoint_losses)
    return total


def robust_loss_scipy(
    policy: tuple[int, ...],
    prior: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    loss: np.ndarray,
) -> float:
    """Independent LP oracle for a fixed policy; one transportation LP/state."""
    total = 0.0
    a_eq = np.array(
        [
            [1.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
        ]
    )
    for state in range(3):
        b_eq = np.array([1.0, p_a[state], p_b[state]], dtype=float)
        c = np.array([loss[policy[i], state] for i in range(4)], dtype=float)
        result = linprog(
            -c,
            A_eq=a_eq,
            b_eq=b_eq,
            bounds=[(0.0, None)] * 4,
            method="highs",
        )
        if not result.success:
            raise RuntimeError(f"SciPy coupling LP failed: {result.message}")
        total += float(prior[state]) * float(-result.fun)
    return total


def best_joint_policy(
    prior: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, loss: np.ndarray
) -> tuple[float, tuple[int, ...]]:
    values = (
        (robust_loss_frechet(policy, prior, p_a, p_b, loss), policy)
        for policy in JOINT_POLICIES
    )
    return min(values, key=lambda item: (item[0], item[1]))


def best_single_source(
    prior: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, loss: np.ndarray
) -> tuple[float, str, tuple[int, int]]:
    candidates = []
    for source in ("A", "B"):
        for action_by_signal in itertools.product(range(3), repeat=2):
            if source == "A":
                policy = tuple(
                    action_by_signal[a_signal] for a_signal, _ in SIGNAL_PROFILES
                )
            else:
                policy = tuple(
                    action_by_signal[b_signal] for _, b_signal in SIGNAL_PROFILES
                )
            value = robust_loss_frechet(policy, prior, p_a, p_b, loss)
            # Dependence does not affect a policy that ignores the other source.
            candidates.append((value, source, action_by_signal))
    return min(candidates, key=lambda item: (item[0], item[1], item[2]))


def generate_case(
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    prior = rng.dirichlet(np.ones(3) * 1.5)
    p_a = rng.uniform(0.03, 0.97, 3)
    p_b = rng.uniform(0.03, 0.97, 3)
    loss = np.ones((3, 3), dtype=float)
    np.fill_diagonal(loss, 0.0)
    loss = np.clip(loss + rng.normal(0.0, 0.18, (3, 3)), 0.0, 1.0)
    return prior, p_a, p_b, loss


def encode_fixture(
    prior: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    loss: np.ndarray,
    joint: tuple[float, tuple[int, ...]],
    single: tuple[float, str, tuple[int, int]],
    scipy_joint: float,
    scipy_single: float,
    trial_one_based: int,
) -> dict:
    return {
        "fixture_id": "ORSE-F3-3STATE-3ACTION-14437-TRIAL-22",
        "selection": {
            "seed": SEED,
            "generator_trial_one_based": trial_one_based,
            "selection_rule": (
                "first fixture with best_single_source_loss - best_joint_loss > 0.08"
            ),
            "confirmatory_status": (
                "frozen existence regression only; not a representative benchmark sample"
            ),
        },
        "states": [f"s{i}" for i in range(3)],
        "prior": prior.tolist(),
        "sources": {
            "A": {"P(signal_1 | state)": p_a.tolist()},
            "B": {"P(signal_1 | state)": p_b.tolist()},
        },
        "actions": ["act0", "act1", "act2"],
        "loss_by_action_state": loss.tolist(),
        "profile_order": ["A0B0", "A0B1", "A1B0", "A1B1"],
        "optimal_joint_policy_action_indices": list(joint[1]),
        "best_single_source": {
            "source": single[1],
            "action_by_signal_indices": list(single[2]),
        },
        "results": {
            "frechet_exact_joint_worst_case_expected_loss": joint[0],
            "frechet_best_single_source_worst_case_expected_loss": single[0],
            "joint_advantage": single[0] - joint[0],
            "scipy_joint_worst_case_expected_loss": scipy_joint,
            "scipy_best_single_source_worst_case_expected_loss": scipy_single,
            "scipy_joint_lp_gap": abs(joint[0] - scipy_joint),
            "scipy_best_source_lp_gap": abs(single[0] - scipy_single),
        },
        "claim_ceiling": (
            "A frozen synthetic existence case only. It does not establish a typical "
            "gain, a general theorem, external benchmark performance, or SOTA superiority."
        ),
    }


def main() -> None:
    rng = np.random.default_rng(SEED)
    gains: list[float] = []
    frozen = None
    for trial in range(1, SWEEP_CASES + 1):
        prior, p_a, p_b, loss = generate_case(rng)
        joint = best_joint_policy(prior, p_a, p_b, loss)
        single = best_single_source(prior, p_a, p_b, loss)
        gain = single[0] - joint[0]
        gains.append(gain)
        if frozen is None and gain > 0.08:
            scipy_joint = min(
                (
                    robust_loss_scipy(policy, prior, p_a, p_b, loss),
                    policy,
                )
                for policy in JOINT_POLICIES
            )[0]
            scipy_single = min(
                (
                    robust_loss_scipy(
                        tuple(
                            acts[a_signal] for a_signal, _ in SIGNAL_PROFILES
                        )
                        if source == "A"
                        else tuple(
                            acts[b_signal] for _, b_signal in SIGNAL_PROFILES
                        ),
                        prior,
                        p_a,
                        p_b,
                        loss,
                    ),
                    source,
                    acts,
                )
                for source in ("A", "B")
                for acts in itertools.product(range(3), repeat=2)
            )[0]
            frozen = encode_fixture(
                prior,
                p_a,
                p_b,
                loss,
                joint,
                single,
                scipy_joint,
                scipy_single,
                trial,
            )

    if frozen is None:
        raise RuntimeError("No fixture met the disclosed search threshold")

    gain_array = np.asarray(gains, dtype=float)
    report = {
        "script": "f3_binary_coupling_sweep.py",
        "seed": SEED,
        "generator_cases": SWEEP_CASES,
        "generator": {
            "prior": "Dirichlet([1.5, 1.5, 1.5])",
            "source_marginals": (
                "Independent Uniform(0.03, 0.97) per state and source"
            ),
            "loss": (
                "3x3 identity-zero / off-diagonal-one matrix plus N(0, 0.18) noise, "
                "clipped to [0,1]"
            ),
            "decision_rules": (
                "All 3^4 deterministic joint policies; all 3^2 policies for each single source"
            ),
            "dependence": (
                "All state-conditional 2x2 couplings satisfying each Bernoulli source "
                "marginal; exact Frechet interval endpoints"
            ),
        },
        "sweep_summary": {
            "mean_joint_advantage": float(gain_array.mean()),
            "median_joint_advantage": float(np.median(gain_array)),
            "fraction_joint_better_than_best_source": float(
                np.mean(gain_array > 1e-10)
            ),
            "p10_joint_advantage": float(np.quantile(gain_array, 0.10)),
            "p90_joint_advantage": float(np.quantile(gain_array, 0.90)),
            "maximum_joint_advantage": float(gain_array.max()),
            "minimum_joint_advantage": float(gain_array.min()),
        },
        "frozen_fixture": frozen,
        "claim_ceiling": (
            "The sweep describes only this declared synthetic generator. The fixture "
            "was selected by a thresholded search within the sweep and is not a "
            "confirmatory estimate. The sweep is not a real-world or external benchmark."
        ),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
