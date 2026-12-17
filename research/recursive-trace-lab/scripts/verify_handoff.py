#!/usr/bin/env python3
"""Independent Fraction oracle for RTL first-return and frame-handoff fixtures."""
from fractions import Fraction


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
        d = a[col][col]
        a[col] = [v / d for v in a[col]]
        b[col] = [v / d for v in b[col]]
        for r in range(n):
            if r == col:
                continue
            factor = a[r][col]
            a[r] = [x - factor * y for x, y in zip(a[r], a[col])]
            b[r] = [x - factor * y for x, y in zip(b[r], b[col])]
    return b


def trace(p, visible):
    visible = list(visible)
    hidden = [i for i in range(len(p)) if i not in visible]
    if not hidden:
        return [[p[i][j] for j in visible] for i in visible]
    a = [[p[i][j] for j in visible] for i in visible]
    b = [[p[i][j] for j in hidden] for i in visible]
    q = [[p[i][j] for j in hidden] for i in hidden]
    r = [[p[i][j] for j in visible] for i in hidden]
    m = [[Fraction(i == j) - q[i][j] for j in range(len(hidden))]
         for i in range(len(hidden))]
    x = solve(m, r)
    return [[a[i][j] + sum(b[i][k] * x[k][j] for k in range(len(hidden)))
             for j in range(len(visible))] for i in range(len(visible))]


def first_hit(p, target):
    n = len(p)
    target_set = set(target)
    can_reach = [i in target_set for i in range(n)]
    changed = True
    while changed:
        changed = False
        for i in range(n):
            if not can_reach[i] and any(
                p[i][j] > 0 and can_reach[j] for j in range(n)
            ):
                can_reach[i] = True
                changed = True

    eligible = [
        i for i in range(n) if i not in target_set and can_reach[i]
    ]
    out = [[Fraction(0) for _ in target] for _ in range(n)]
    hit = [Fraction(0) for _ in range(n)]
    duration = [None for _ in range(n)]

    for j, state in enumerate(target):
        out[state][j] = Fraction(1)
        hit[state] = Fraction(1)
        duration[state] = Fraction(0)

    if eligible:
        q = [[p[i][j] for j in eligible] for i in eligible]
        a = [[Fraction(i == j) - q[i][j] for j in range(len(eligible))]
             for i in range(len(eligible))]
        rhs = [[p[i][j] for j in target] for i in eligible]
        h = solve(a, rhs)
        h_total = []
        for ii, state in enumerate(eligible):
            out[state] = h[ii]
            hit[state] = sum(h[ii])
            h_total.append([hit[state]])
        g = solve(a, h_total)
        for ii, state in enumerate(eligible):
            if hit[state] > 0:
                duration[state] = g[ii][0] / hit[state]

    nonarrival = [1 - x for x in hit]
    return out, hit, nonarrival, duration


def main():
    q = [
        [Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)],
        [Fraction(1, 4), Fraction(3, 4), Fraction(0)],
        [Fraction(1, 3), Fraction(2, 3), Fraction(0)],
    ]
    expected = {
        (0, 1): [[Fraction(7, 12), Fraction(5, 12)],
                 [Fraction(1, 4), Fraction(3, 4)]],
        (0, 2): [[Fraction(3, 4), Fraction(1, 4)],
                 [Fraction(1), Fraction(0)]],
        (1, 2): [[Fraction(7, 8), Fraction(1, 8)],
                 [Fraction(5, 6), Fraction(1, 6)]],
    }
    for window, reference in expected.items():
        actual = trace(q, window)
        assert actual == reference
        assert all(sum(row) == 1 for row in actual)

    # Cross-frame handoff with finite conditional hitting times.
    p = [
        [Fraction(0), Fraction(1, 2), Fraction(1, 2), Fraction(0)],
        [Fraction(0), Fraction(1, 2), Fraction(1, 2), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(1)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(1)],
    ]
    _, hit, nonarrival, duration = first_hit(p, [3])
    assert hit == [1, 1, 1, 1]
    assert duration == [3, 3, 1, 0]
    assert nonarrival == [0, 0, 0, 0]

    # A branch that can become trapped forever: preserve its missing mass.
    trap = [
        [Fraction(0), Fraction(1, 2), Fraction(1, 2)],
        [Fraction(0), Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(1)],
    ]
    probabilities, hit, nonarrival, duration = first_hit(trap, [2])
    assert hit == [Fraction(1, 2), 0, 1]
    assert nonarrival == [Fraction(1, 2), 1, 0]
    assert duration == [Fraction(1), None, Fraction(0)]
    assert probabilities[0] == [Fraction(1, 2)]

    # Ordered target semantics and a reachable non-target absorbing class.
    multi = [
        [Fraction(0), Fraction(1, 4), Fraction(1, 4), Fraction(1, 2)],
        [Fraction(0), Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(1)],
    ]
    probabilities, hit, nonarrival, _ = first_hit(multi, [2, 1])
    assert probabilities[0] == [Fraction(1, 4), Fraction(1, 4)]
    assert hit[0] == Fraction(1, 2)
    assert nonarrival[0] == Fraction(1, 2)

    # Recompute the earlier 2025 printed input matrix under the stated formula.
    q25 = [
        [Fraction(1, 5), Fraction(3, 10), Fraction(1, 2)],
        [Fraction(1, 2), Fraction(1, 10), Fraction(2, 5)],
        [Fraction(2, 5), Fraction(1, 2), Fraction(1, 10)],
    ]
    assert trace(q25, [0, 1]) == [
        [Fraction(19, 45), Fraction(26, 45)],
        [Fraction(61, 90), Fraction(29, 90)],
    ]

    print("PASS: three exact-rational 2026 trace fixtures")
    print("PASS: exact first-hit probabilities and conditional durations")
    print("PASS: non-arrival mass retained for non-returning paths")
    print("PASS: target ordering and non-target closed-class handling")
    print("PASS: 2025 printed-input source-audit recomputation")


if __name__ == "__main__":
    main()
