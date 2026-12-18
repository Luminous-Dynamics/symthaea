#!/usr/bin/env python3
"""State-conditioned occupancy-weighted path-law TV certificates.

For two finite Markov kernels P and Q with a shared initial distribution, a
finite-horizon telescoping hybrid argument gives:
  TV(P_path, Q_path) <= sum_{t=0}^{H-1} sum_s d_t^P(s) * TV(P_s, Q_s),
where d_t^P is the reference occupancy at step t.

The ordinary uniform bound H * max_s TV(P_s,Q_s) is recovered by replacing
each state occupancy with one. A conservative occupancy envelope can be
propagated when P is estimated: if each reference row lies within TV rho_s
of an empirical row P_hat_s, then
  u_{t+1}(y) = sum_s u_t(s) * min(1, P_hat_s(y) + rho_s)
is a componentwise upper bound on the true occupancy. It may be loose, but
allows occupancy weighting without assuming known reference probabilities.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from fractions import Fraction
from pathlib import Path

SEED = 0x57A7E0CC

class CertificateError(ValueError):
    pass

def require(ok: bool, message: str) -> None:
    if not ok:
        raise CertificateError(message)

def normalize_row(row: dict[str, Fraction], states: tuple[str, ...]) -> None:
    require(set(row) == set(states), "transition row must cover every declared state")
    require(all(isinstance(p, Fraction) and p >= 0 for p in row.values()),
            "transition probabilities must be nonnegative exact fractions")
    require(sum(row.values(), Fraction(0)) == 1, "transition row is not exactly normalized")

def validate_kernel(
    states: tuple[str, ...],
    kernel: dict[str, dict[str, Fraction]],
) -> None:
    require(bool(states) and len(states) == len(set(states)), "invalid state manifest")
    require(set(kernel) == set(states), "kernel must provide one row for every state")
    for state in states:
        normalize_row(kernel[state], states)

def validate_initial(
    states: tuple[str, ...],
    initial: dict[str, Fraction],
) -> None:
    require(set(initial) == set(states), "initial distribution must cover all states")
    require(all(isinstance(p, Fraction) and p >= 0 for p in initial.values()),
            "initial mass must be nonnegative exact fractions")
    require(sum(initial.values(), Fraction(0)) == 1, "initial distribution not normalized")

def tv_distance(p: dict[str, Fraction], q: dict[str, Fraction]) -> Fraction:
    require(sum(p.values(), Fraction(0)) == 1, "left distribution is not normalized")
    require(sum(q.values(), Fraction(0)) == 1, "right distribution is not normalized")
    keys = set(p) | set(q)
    return sum((abs(p.get(k, Fraction(0)) - q.get(k, Fraction(0))) for k in keys),
               Fraction(0)) / 2

def kernel_row_errors(
    states: tuple[str, ...],
    reference: dict[str, dict[str, Fraction]],
    approximate: dict[str, dict[str, Fraction]],
) -> dict[str, Fraction]:
    validate_kernel(states, reference)
    validate_kernel(states, approximate)
    return {s: tv_distance(reference[s], approximate[s]) for s in states}

def propagate_occupancy(
    occupancy: dict[str, Fraction],
    kernel: dict[str, dict[str, Fraction]],
) -> dict[str, Fraction]:
    nxt = {state: Fraction(0) for state in kernel}
    for source, mass in occupancy.items():
        for destination, probability in kernel[source].items():
            nxt[destination] += mass * probability
    require(sum(nxt.values(), Fraction(0)) == 1, "propagated occupancy not normalized")
    return nxt

def occupancy_sequence(
    states: tuple[str, ...],
    initial: dict[str, Fraction],
    kernel: dict[str, dict[str, Fraction]],
    horizon: int,
) -> tuple[dict[str, Fraction], ...]:
    require(horizon >= 1, "horizon must be positive")
    validate_kernel(states, kernel)
    validate_initial(states, initial)
    result = []
    current = dict(initial)
    for _ in range(horizon):
        result.append(current)
        current = propagate_occupancy(current, kernel)
    return tuple(result)

def enumerate_path_law(
    states: tuple[str, ...],
    initial: dict[str, Fraction],
    kernel: dict[str, dict[str, Fraction]],
    horizon: int,
) -> dict[tuple[str, ...], Fraction]:
    """Exact full trajectory law, including repeated/absorbing states."""
    validate_kernel(states, kernel)
    validate_initial(states, initial)
    paths = {
        (state,): mass for state, mass in initial.items() if mass > 0
    }
    for _ in range(horizon):
        nxt: dict[tuple[str, ...], Fraction] = {}
        for path, mass in paths.items():
            source = path[-1]
            for destination, probability in kernel[source].items():
                if probability == 0:
                    continue
                new_path = path + (destination,)
                nxt[new_path] = nxt.get(new_path, Fraction(0)) + mass * probability
        paths = nxt
    require(sum(paths.values(), Fraction(0)) == 1, "path law not normalized")
    return paths

def occupancy_weighted_bound(
    states: tuple[str, ...],
    initial: dict[str, Fraction],
    reference: dict[str, dict[str, Fraction]],
    approximate: dict[str, dict[str, Fraction]],
    horizon: int,
) -> dict:
    errors = kernel_row_errors(states, reference, approximate)
    occupancies = occupancy_sequence(states, initial, reference, horizon)
    contributions = tuple(
        sum((occupancy[state] * errors[state] for state in states), Fraction(0))
        for occupancy in occupancies
    )
    weighted = min(Fraction(1), sum(contributions, Fraction(0)))
    uniform = min(Fraction(1), horizon * max(errors.values()))
    p_paths = enumerate_path_law(states, initial, reference, horizon)
    q_paths = enumerate_path_law(states, initial, approximate, horizon)
    actual = tv_distance(p_paths, q_paths)
    return {
        "actual_path_law_tv": actual,
        "row_tv_errors": errors,
        "reference_occupancies": occupancies,
        "per_step_weighted_contributions": contributions,
        "occupancy_weighted_bound": weighted,
        "uniform_bound": uniform,
        "weighted_bound_holds": actual <= weighted,
        "weighted_no_worse_than_uniform": weighted <= uniform,
    }

def propagate_occupancy_upper(
    states: tuple[str, ...],
    initial: dict[str, Fraction],
    empirical_kernel: dict[str, dict[str, Fraction]],
    row_radii: dict[str, Fraction],
    horizon: int,
) -> tuple[dict[str, Fraction], ...]:
    """Conservative componentwise occupancy upper envelope.

    If TV(P_s, P_hat_s) <= rho_s then P_s(y) <= min(1,P_hat_s(y)+rho_s).
    Repeatedly propagating those componentwise upper transition values gives
    a conservative occupancy envelope. Its total mass may exceed one.
    """
    validate_initial(states, initial)
    validate_kernel(states, empirical_kernel)
    require(set(row_radii) == set(states), "one row radius is required per state")
    require(all(Fraction(0) <= x <= Fraction(1) for x in row_radii.values()),
            "row radii must lie in [0,1]")
    result = []
    current = dict(initial)
    for _ in range(horizon):
        result.append(current)
        nxt = {s: Fraction(0) for s in states}
        for source in states:
            for destination in states:
                upper_transition = min(
                    Fraction(1),
                    empirical_kernel[source][destination] + row_radii[source],
                )
                nxt[destination] += current[source] * upper_transition
        current = nxt
    return tuple(result)

def occupancy_weighted_bound_with_uncertainty(
    states: tuple[str, ...],
    initial: dict[str, Fraction],
    empirical_reference: dict[str, dict[str, Fraction]],
    reference_row_radii: dict[str, Fraction],
    local_operator_errors: dict[str, Fraction],
    horizon: int,
) -> dict:
    """Combine an occupancy envelope with local operator error certificates."""
    envelope = propagate_occupancy_upper(
        states, initial, empirical_reference, reference_row_radii, horizon
    )
    require(set(local_operator_errors) == set(states), "local error map must cover states")
    require(all(Fraction(0) <= x <= Fraction(1) for x in local_operator_errors.values()),
            "local operator error must be in [0,1]")
    contributions = tuple(
        sum((upper[state] * local_operator_errors[state] for state in states), Fraction(0))
        for upper in envelope
    )
    bound = min(Fraction(1), sum(contributions, Fraction(0)))
    return {
        "occupancy_upper_envelope": envelope,
        "weighted_error_contributions": contributions,
        "occupancy_weighted_bound": bound,
    }

def random_kernel(rng: random.Random, states: tuple[str, ...]) -> dict[str, dict[str, Fraction]]:
    kernel = {}
    for source in states:
        weights = [rng.randint(0, 8) for _ in states]
        if sum(weights) == 0:
            weights[rng.randrange(len(states))] = 1
        total = sum(weights)
        kernel[source] = {
            target: Fraction(weight, total)
            for target, weight in zip(states, weights)
        }
    return kernel

def fixture_result() -> dict:
    states = ("S", "G", "B", "C", "N")
    initial = {s: Fraction(int(s == "S")) for s in states}
    reference = {
        "S": {"S": Fraction(0), "G": Fraction(94,100), "B": Fraction(3,200), "C": Fraction(0), "N": Fraction(9,200)},
        "G": {"S": Fraction(0), "G": Fraction(1), "B": Fraction(0), "C": Fraction(0), "N": Fraction(0)},
        "B": {"S": Fraction(0), "G": Fraction(0), "B": Fraction(0), "C": Fraction(1), "N": Fraction(0)},
        "C": {"S": Fraction(0), "G": Fraction(4,5), "B": Fraction(0), "C": Fraction(0), "N": Fraction(1,5)},
        "N": {"S": Fraction(0), "G": Fraction(0), "B": Fraction(0), "C": Fraction(0), "N": Fraction(1)},
    }
    approximate = {
        **reference,
        "B": {"S": Fraction(0), "G": Fraction(1,2), "B": Fraction(0), "C": Fraction(0), "N": Fraction(1,2)},
        "C": {"S": Fraction(0), "G": Fraction(1,2), "B": Fraction(0), "C": Fraction(0), "N": Fraction(1,2)},
    }
    result = occupancy_weighted_bound(states, initial, reference, approximate, 3)
    require(result["weighted_bound_holds"], "branching graph weighted bound failed")
    require(result["weighted_no_worse_than_uniform"], "weighted bound exceeds uniform")
    require(result["occupancy_weighted_bound"] < result["uniform_bound"],
            "rare-branch graph should strictly tighten uniform bound")

    # Row-statistical uncertainty envelope contains exact reference occupancies.
    empirical = {
        s: dict(row) for s, row in reference.items()
    }
    radii = {s: Fraction(0) for s in states}
    radii["S"] = Fraction(1,100)
    radii["B"] = Fraction(1,10)
    radii["C"] = Fraction(1,10)
    upper = propagate_occupancy_upper(states, initial, empirical, radii, 4)
    true = occupancy_sequence(states, initial, reference, 4)
    require(all(
        true[t][s] <= upper[t][s]
        for t in range(4) for s in states
    ), "occupancy envelope failed to cover reference occupancy")

    return {
        "actual_path_law_tv": str(result["actual_path_law_tv"]),
        "occupancy_weighted_bound": str(result["occupancy_weighted_bound"]),
        "uniform_bound": str(result["uniform_bound"]),
        "reference_occupancy_by_step": [
            {s: str(v) for s, v in row.items()} for row in result["reference_occupancies"]
        ],
        "occupancy_upper_envelope_covers_exact": True,
    }

def property_oracle(cases: int, seed: int = SEED) -> dict:
    rng = random.Random(seed)
    strict = 0
    max_actual = Fraction(0)
    max_weighted = Fraction(0)
    max_uniform = Fraction(0)
    envelope_cases = 0
    max_envelope_bound = Fraction(0)
    for case in range(cases):
        n = rng.randint(2, 4)
        states = tuple(f"s{i}" for i in range(n))
        initial_index = rng.randrange(n)
        initial = {s: Fraction(int(i == initial_index)) for i, s in enumerate(states)}
        p = random_kernel(rng, states)
        q = random_kernel(rng, states)
        r = random_kernel(rng, states)
        horizon = rng.randint(1, 4)
        result = occupancy_weighted_bound(states, initial, p, q, horizon)
        require(result["weighted_bound_holds"], f"weighted TV inequality failed case {case}")
        require(result["weighted_no_worse_than_uniform"], f"weighted bound exceeds uniform case {case}")
        max_actual = max(max_actual, result["actual_path_law_tv"])
        max_weighted = max(max_weighted, result["occupancy_weighted_bound"])
        max_uniform = max(max_uniform, result["uniform_bound"])
        strict += int(result["occupancy_weighted_bound"] < result["uniform_bound"])

        # Model the reference kernel P as unknown. Q is an empirical centre
        # with a simultaneous exact row-TV radius large enough to contain P.
        # R is the approximate operator whose local defects must be weighted.
        reference_row_radii = kernel_row_errors(states, p, q)
        local_operator_errors = kernel_row_errors(states, p, r)
        uncertain = occupancy_weighted_bound_with_uncertainty(
            states, initial, q, reference_row_radii,
            local_operator_errors, horizon
        )
        true_occupancies = occupancy_sequence(states, initial, p, horizon)
        envelope = uncertain["occupancy_upper_envelope"]
        require(all(
            true_occupancies[t][state] <= envelope[t][state]
            for t in range(horizon) for state in states
        ), f"occupancy envelope failed case {case}")
        actual_p_r = tv_distance(
            enumerate_path_law(states, initial, p, horizon),
            enumerate_path_law(states, initial, r, horizon)
        )
        require(actual_p_r <= uncertain["occupancy_weighted_bound"],
                f"confidence-weighted occupancy bound failed case {case}")
        envelope_cases += 1
        max_envelope_bound = max(
            max_envelope_bound, uncertain["occupancy_weighted_bound"]
        )
    return {
        "status": "PASS",
        "cases": cases,
        "seed": f"0x{seed:X}",
        "maximum_actual_path_tv": str(max_actual),
        "maximum_occupancy_weighted_bound": str(max_weighted),
        "maximum_uniform_bound": str(max_uniform),
        "strict_tightening_cases": strict,
        "confidence_occupancy_envelope_cases": envelope_cases,
        "maximum_confidence_occupancy_weighted_bound": str(max_envelope_bound),
    }

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=2000)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    fixture = fixture_result()
    properties = property_oracle(args.cases)
    result = {"fixture": fixture, "generated_property_oracle": properties}
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")

if __name__ == "__main__":
    main()
