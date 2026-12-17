#!/usr/bin/env python3
"""Seeded exact-rational property checks for finite Markov traces/handoffs."""
from fractions import Fraction
import random


def solve(a, b):
    a = [row[:] for row in a]
    b = [row[:] for row in b]
    n = len(a)
    if n == 0:
        return []
    for col in range(n):
        pivot = next((r for r in range(col, n) if a[r][col] != 0), None)
        if pivot is None:
            raise ValueError("singular system")
        a[col], a[pivot] = a[pivot], a[col]
        b[col], b[pivot] = b[pivot], b[col]
        diagonal = a[col][col]
        a[col] = [x / diagonal for x in a[col]]
        b[col] = [x / diagonal for x in b[col]]
        for row in range(n):
            if row == col:
                continue
            factor = a[row][col]
            a[row] = [x - factor * y for x, y in zip(a[row], a[col])]
            b[row] = [x - factor * y for x, y in zip(b[row], b[col])]
    return b


def trace(p, visible):
    visible = list(visible)
    visible_set = set(visible)
    hidden = [i for i in range(len(p)) if i not in visible_set]
    if not hidden:
        return [[p[i][j] for j in visible] for i in visible]
    p_ww = [[p[i][j] for j in visible] for i in visible]
    p_wh = [[p[i][j] for j in hidden] for i in visible]
    p_hh = [[p[i][j] for j in hidden] for i in hidden]
    p_hw = [[p[i][j] for j in visible] for i in hidden]
    system = [[Fraction(i == j) - p_hh[i][j] for j in range(len(hidden))]
              for i in range(len(hidden))]
    x = solve(system, p_hw)
    return [[p_ww[i][j] + sum(p_wh[i][k] * x[k][j] for k in range(len(hidden)))
             for j in range(len(visible))] for i in range(len(visible))]


def first_hit(p, target):
    n = len(p)
    target_set = set(target)
    can_reach = [i in target_set for i in range(n)]
    changed = True
    while changed:
        changed = False
        for i in range(n):
            if not can_reach[i] and any(p[i][j] > 0 and can_reach[j] for j in range(n)):
                can_reach[i] = True
                changed = True
    eligible = [i for i in range(n) if i not in target_set and can_reach[i]]
    probs = [[Fraction(0) for _ in target] for _ in range(n)]
    hit = [Fraction(0) for _ in range(n)]
    duration = [None for _ in range(n)]
    for k, state in enumerate(target):
        probs[state][k] = Fraction(1)
        hit[state] = Fraction(1)
        duration[state] = Fraction(0)
    if eligible:
        q = [[p[i][j] for j in eligible] for i in eligible]
        system = [[Fraction(i == j) - q[i][j] for j in range(len(eligible))]
                  for i in range(len(eligible))]
        rhs = [[p[i][j] for j in target] for i in eligible]
        h = solve(system, rhs)
        total_rhs = []
        for r, state in enumerate(eligible):
            probs[state] = h[r]
            hit[state] = sum(h[r])
            total_rhs.append([hit[state]])
        g = solve(system, total_rhs)
        for r, state in enumerate(eligible):
            if hit[state] > 0:
                duration[state] = g[r][0] / hit[state]
    return probs, hit, [1 - x for x in hit], duration


def assert_stochastic(p):
    assert all(sum(row) == 1 for row in p)
    assert all(0 <= x <= 1 for row in p for x in row)


def main():
    rng = random.Random(0x52544C)
    cases = 250
    for case in range(cases):
        n = rng.randint(3, 8)
        rows = []
        for _ in range(n):
            weights = [rng.randint(1, 9) for _ in range(n)]
            total = sum(weights)
            rows.append([Fraction(w, total) for w in weights])
        p = rows
        assert_stochastic(p)

        b_size = rng.randint(2, n)
        b = sorted(rng.sample(range(n), b_size))
        a_size = rng.randint(1, b_size)
        a = sorted(rng.sample(b, a_size))
        direct = trace(p, a)
        intermediate = trace(p, b)
        b_positions = [b.index(state) for state in a]
        nested = trace(intermediate, b_positions)
        assert direct == nested, (case, n, a, b, direct, nested)
        assert_stochastic(direct)

        _, hit, nonarrival, duration = first_hit(p, a)
        assert all(value == 1 for value in hit)
        assert all(value == 0 for value in nonarrival)
        assert all(value is not None and value >= 0 for value in duration)

    trap = [
        [Fraction(0), Fraction(1, 2), Fraction(1, 2)],
        [Fraction(0), Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(1)],
    ]
    _, hit, nonarrival, duration = first_hit(trap, [2])
    assert hit == [Fraction(1, 2), 0, 1]
    assert nonarrival == [Fraction(1, 2), 1, 0]
    assert duration == [Fraction(1), None, Fraction(0)]

    print(f"PASS: {cases} seeded exact-rational random kernels")
    print("PASS: direct trace equals nested trace in every generated case")
    print("PASS: stochasticity and first-hit mass conservation in every case")
    print("PASS: explicit non-arrival probability for a reachable closed class")
    print("seed=0x52544C")


if __name__ == "__main__":
    main()
