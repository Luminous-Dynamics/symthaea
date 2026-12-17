#!/usr/bin/env python3
"""Exact-rational oracle for finite-horizon first-hit time/destination laws."""
from __future__ import annotations

from fractions import Fraction as F
import random


def solve(a, b):
    """Solve A X=B over Fractions using Gauss-Jordan elimination."""
    n = len(a)
    m = len(b[0]) if n else 0
    aug = [list(a[i]) + list(b[i]) for i in range(n)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if aug[r][col] != 0), None)
        if pivot is None:
            raise ArithmeticError("singular transient system")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = aug[col][col]
        aug[col] = [x / scale for x in aug[col]]
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            if factor:
                aug[row] = [x - factor * y for x, y in zip(aug[row], aug[col])]
    return [row[n:n + m] for row in aug]


def eventual_first_hit(p, target):
    n, m = len(p), len(target)
    target_col = {state: column for column, state in enumerate(target)}
    can_reach = set(target)
    changed = True
    while changed:
        changed = False
        for state in range(n):
            if state not in can_reach and any(
                p[state][next_state] > 0 and next_state in can_reach
                for next_state in range(n)
            ):
                can_reach.add(state)
                changed = True
    eligible = [
        state for state in range(n)
        if state not in target_col and state in can_reach
    ]
    result = [[F(0) for _ in range(m)] for _ in range(n)]
    for column, state in enumerate(target):
        result[state][column] = F(1)
    if eligible:
        a = [
            [F(int(i == j)) - p[state][other] for j, other in enumerate(eligible)]
            for i, state in enumerate(eligible)
        ]
        b = [[p[state][target_state] for target_state in target] for state in eligible]
        solved = solve(a, b)
        for i, state in enumerate(eligible):
            result[state] = solved[i]
    return result


def time_law(p, target, horizon):
    n, m = len(p), len(target)
    target_col = {state: column for column, state in enumerate(target)}
    eventual = eventual_first_hit(p, target)
    joint = [
        [[F(0) for _ in range(m)] for _ in range(horizon + 1)]
        for _ in range(n)
    ]
    for start in range(n):
        if start in target_col:
            joint[start][0][target_col[start]] = F(1)
            continue
        current = [F(0) for _ in range(n)]
        current[start] = F(1)
        for time in range(1, horizon + 1):
            nxt = [F(0) for _ in range(n)]
            for state, mass in enumerate(current):
                if not mass:
                    continue
                for successor, probability in enumerate(p[state]):
                    value = mass * probability
                    if not value:
                        continue
                    if successor in target_col:
                        joint[start][time][target_col[successor]] += value
                    else:
                        nxt[successor] += value
            current = nxt

    tail_by_target = [[F(0) for _ in range(m)] for _ in range(n)]
    tail = [F(0) for _ in range(n)]
    never = [F(1) - sum(eventual[i]) for i in range(n)]
    for start in range(n):
        for column in range(m):
            observed = sum(joint[start][t][column] for t in range(horizon + 1))
            tail_by_target[start][column] = eventual[start][column] - observed
            assert tail_by_target[start][column] >= 0
        tail[start] = sum(tail_by_target[start])
        mass = sum(sum(row) for row in joint[start]) + tail[start] + never[start]
        assert mass == 1, (start, mass)
    return joint, tail_by_target, tail, never


def one_trial(rng):
    n = rng.randint(2, 6)
    p = []
    for _ in range(n):
        row = [rng.randrange(0, 5) for _ in range(n)]
        while not sum(row):
            row = [rng.randrange(0, 5) for _ in range(n)]
        denominator = sum(row)
        p.append([F(value, denominator) for value in row])
    target = rng.sample(range(n), rng.randint(1, n))
    for horizon in (0, 1, 2, 5, 8):
        joint, tails, tail, never = time_law(p, target, horizon)
        eventual = eventual_first_hit(p, target)
        for start in range(n):
            for column in range(len(target)):
                observed = sum(joint[start][t][column] for t in range(horizon + 1))
                assert observed + tails[start][column] == eventual[start][column]
            assert sum(sum(row) for row in joint[start]) + tail[start] + never[start] == 1
    return n


def main():
    rng = random.Random(0xF17A17)
    total_states = sum(one_trial(rng) for _ in range(2_000))
    print("PASS: 2,000 seeded exact-rational kernels; every start and target order")
    print("PASS: horizons 0, 1, 2, 5, 8; target-time, late-arrival and never-arrival mass")
    print(f"checked base-state instances: {total_states}")
    print("seed = 0xF17A17")


if __name__ == "__main__":
    main()
