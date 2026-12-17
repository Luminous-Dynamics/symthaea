#!/usr/bin/env python3
"""Exact-rational verifier for the symthaea-markov first-return fixture."""
from fractions import Fraction
import json
from pathlib import Path

FIXTURE = Path(__file__).with_name("first_return_profile_fixture.json")


def q(value):
    return Fraction(value)


def verify(data):
    p = [[q(x) for x in row] for row in data["transition"]]
    visible = data["observer_states"]
    hidden = [i for i in range(len(p)) if i not in visible]
    horizon = data["horizon"]
    assert p and all(len(row) == len(p) for row in p)
    assert all(sum(row) == 1 and all(0 <= x <= 1 for x in row) for row in p)
    assert visible and len(set(visible)) == len(visible)

    returns = [[[p[s][d] for d in visible] for s in visible]]
    hidden_mass = [[p[s][h] for h in hidden] for s in visible]
    unresolved = [[sum(row) for row in hidden_mass]]

    for _ in range(2, horizon + 1):
        r_now = [[Fraction(0) for _ in visible] for _ in visible]
        h_next = [[Fraction(0) for _ in hidden] for _ in visible]
        for i in range(len(visible)):
            for hi, h in enumerate(hidden):
                mass = hidden_mass[i][hi]
                for j, d in enumerate(visible):
                    r_now[i][j] += mass * p[h][d]
                for hj, h2 in enumerate(hidden):
                    h_next[i][hj] += mass * p[h][h2]
        returns.append(r_now)
        hidden_mass = h_next
        unresolved.append([sum(row) for row in hidden_mass])

    expected_returns = [[[q(x) for x in row] for row in matrix]
                        for matrix in data["return_by_step"]]
    expected_unresolved = [[q(x) for x in row]
                           for row in data["unresolved_mass_by_step"]]
    assert returns == expected_returns
    assert unresolved == expected_unresolved

    max_residual = Fraction(0)
    for i in range(len(visible)):
        cumulative = Fraction(0)
        for t in range(horizon):
            cumulative += sum(returns[t][i])
            max_residual = max(max_residual,
                               abs(Fraction(1) - cumulative - unresolved[t][i]))
    assert max_residual == 0
    return {
        "fixture": data["name"],
        "exact_arithmetic": True,
        "horizon": horizon,
        "observer_states": len(visible),
        "hidden_states": len(hidden),
        "return_cells_checked": sum(len(m) * len(m[0]) for m in returns),
        "mass_conservation_residual": str(max_residual),
        "status": "PASS",
    }


if __name__ == "__main__":
    print(json.dumps(verify(json.loads(FIXTURE.read_text())), indent=2))
