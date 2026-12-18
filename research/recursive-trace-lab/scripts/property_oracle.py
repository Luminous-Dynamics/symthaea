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
    all_hidden = [i for i in range(len(p)) if i not in visible_set]
    reachable = set(visible)
    changed = True
    while changed:
        changed = False
        for state in list(reachable):
            for target in range(len(p)):
                if p[state][target] > 0 and target not in reachable:
                    reachable.add(target)
                    changed = True
    hidden = [i for i in all_hidden if i in reachable]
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


def under_policy(action_kernels, policy):
    """Exact state-conditioned mixture of action-specific Markov kernels."""
    if not action_kernels:
        raise ValueError("empty action set")
    n = len(action_kernels[0])
    action_count = len(action_kernels)
    if len(policy) != n:
        raise ValueError("policy row count mismatch")
    for action in action_kernels:
        assert len(action) == n and all(len(row) == n for row in action)
        assert all(sum(row) == 1 for row in action)
    out = [[Fraction(0) for _ in range(n)] for _ in range(n)]
    for state, row in enumerate(policy):
        if len(row) != action_count or sum(row) != 1 or any(x < 0 or x > 1 for x in row):
            raise ValueError("invalid policy row")
        for action, weight in enumerate(row):
            for target in range(n):
                out[state][target] += weight * action_kernels[action][state][target]
    assert all(sum(row) == 1 for row in out)
    return out


def quotient(p, blocks):
    """Exact rational strong-lumpability quotient; reject non-lumpable blocks."""
    n = len(p)
    owner = {}
    for block_index, block in enumerate(blocks):
        if not block:
            raise ValueError("empty partition block")
        for state in block:
            if state < 0 or state >= n or state in owner:
                raise ValueError("invalid or overlapping partition")
            owner[state] = block_index
    if set(owner) != set(range(n)):
        raise ValueError("incomplete partition")

    out = [[Fraction(0) for _ in blocks] for _ in blocks]
    for source_block, states in enumerate(blocks):
        representative = states[0]
        for destination_block, destinations in enumerate(blocks):
            reference = sum(p[representative][j] for j in destinations)
            out[source_block][destination_block] = reference
            for state in states[1:]:
                value = sum(p[state][j] for j in destinations)
                if value != reference:
                    raise ValueError("partition is not strongly lumpable")
    return out


def return_time_kernel(p, visible, horizon):
    """Exact joint first-return probabilities by elapsed steps and destination."""
    visible = list(visible)
    visible_set = set(visible)
    all_hidden = [i for i in range(len(p)) if i not in visible_set]
    reachable = set(visible)
    changed = True
    while changed:
        changed = False
        for state in list(reachable):
            for target in range(len(p)):
                if p[state][target] > 0 and target not in reachable:
                    reachable.add(target)
                    changed = True
    hidden = [i for i in all_hidden if i in reachable]
    joint = [
        [[Fraction(0) for _ in visible] for _ in range(horizon)]
        for _ in visible
    ]
    tail = [Fraction(0) for _ in visible]

    for i, source in enumerate(visible):
        for j, target in enumerate(visible):
            joint[i][0][j] = p[source][target]
        mass = [p[source][state] for state in hidden]
        for t in range(2, horizon + 1):
            for j, target in enumerate(visible):
                joint[i][t - 1][j] = sum(
                    mass[k] * p[hidden[k]][target] for k in range(len(hidden))
                )
            mass = [
                sum(mass[k] * p[hidden[k]][hidden[j]] for k in range(len(hidden)))
                for j in range(len(hidden))
            ]
        arrived = sum(sum(step) for step in joint[i])
        tail[i] = 1 - arrived
        assert 0 <= tail[i] <= 1

    return joint, tail


def stationary_distribution(p):
    """Exact stationary row vector for a strictly positive finite kernel."""
    n = len(p)
    system = []
    for target in range(n - 1):
        system.append([
            p[source][target] - Fraction(source == target)
            for source in range(n)
        ])
    system.append([Fraction(1) for _ in range(n)])
    rhs = [[Fraction(0)] for _ in range(n - 1)] + [[Fraction(1)]]
    return [row[0] for row in solve(system, rhs)]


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

        # The trace stationary law is the base stationary law restricted to W.
        pi = stationary_distribution(p)
        visible_mass = sum(pi[i] for i in a)
        pi_visible = [pi[i] / visible_mass for i in a]
        traced_stationary = [
            sum(pi_visible[i] * direct[i][j] for i in range(len(a)))
            for j in range(len(a))
        ]
        assert traced_stationary == pi_visible, (case, pi_visible, traced_stationary)

        # Finite-horizon joint destination-duration mass must agree with the
        # exact trace kernel up to the remaining return-time tail.
        joint, return_tail = return_time_kernel(p, a, 40)
        for source in range(len(a)):
            assert sum(sum(step) for step in joint[source]) + return_tail[source] == 1
            for target in range(len(a)):
                captured = sum(joint[source][t][target] for t in range(40))
                assert 0 <= captured <= direct[source][target]
                assert direct[source][target] - captured <= return_tail[source]

        _, hit, nonarrival, duration = first_hit(p, a)
        assert all(value == 1 for value in hit)
        assert all(value == 0 for value in nonarrival)
        assert all(value is not None and value >= 0 for value in duration)

    # Action-conditioned controller mixture and closed-loop trace.
    action0 = [
        [Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(1)],
    ]
    action1 = [
        [Fraction(0), Fraction(1)],
        [Fraction(1), Fraction(0)],
    ]
    policy = [
        [Fraction(1, 4), Fraction(3, 4)],
        [Fraction(1, 2), Fraction(1, 2)],
    ]
    closed_loop = under_policy([action0, action1], policy)
    assert closed_loop == [
        [Fraction(1, 4), Fraction(3, 4)],
        [Fraction(1, 2), Fraction(1, 2)],
    ]
    assert trace(closed_loop, [0]) == [[Fraction(1)]]
    expected_return = 1 + closed_loop[0][1] / (1 - closed_loop[1][1])
    assert expected_return == Fraction(5, 2)

    # Exact strong-lumpability quotient and a negative control.
    lumpable = [
        [Fraction(3, 10), Fraction(3, 10), Fraction(2, 10), Fraction(2, 10)],
        [Fraction(1, 10), Fraction(5, 10), Fraction(3, 10), Fraction(1, 10)],
        [Fraction(1, 10), Fraction(1, 10), Fraction(4, 10), Fraction(4, 10)],
        [Fraction(2, 10), Fraction(0), Fraction(2, 10), Fraction(6, 10)],
    ]
    assert quotient(lumpable, [[0, 1], [2, 3]]) == [
        [Fraction(3, 5), Fraction(2, 5)],
        [Fraction(1, 5), Fraction(4, 5)],
    ]
    non_lumpable = [
        [Fraction(3, 10), Fraction(3, 10), Fraction(2, 10), Fraction(2, 10)],
        [Fraction(1, 10), Fraction(4, 10), Fraction(3, 10), Fraction(2, 10)],
        [Fraction(1, 10), Fraction(1, 10), Fraction(4, 10), Fraction(4, 10)],
        [Fraction(2, 10), Fraction(0), Fraction(2, 10), Fraction(6, 10)],
    ]
    try:
        quotient(non_lumpable, [[0, 1], [2, 3]])
    except ValueError:
        pass
    else:
        raise AssertionError("non-lumpable partition was accepted")

    # Hand-checkable joint-duration examples.
    q = [
        [Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)],
        [Fraction(1, 4), Fraction(3, 4), Fraction(0)],
        [Fraction(1, 3), Fraction(2, 3), Fraction(0)],
    ]
    assert quotient(q, [[0], [1], [2]]) == q
    color_joint, color_tail = return_time_kernel(q, [0, 1], 4)
    assert color_joint[0][0] == [Fraction(1, 2), Fraction(1, 4)]
    assert color_joint[0][1] == [Fraction(1, 12), Fraction(1, 6)]
    assert color_tail == [0, 0]

    geometric = [
        [Fraction(1, 2), Fraction(1, 2)],
        [Fraction(1, 2), Fraction(1, 2)],
    ]
    geometric_joint, geometric_tail = return_time_kernel(geometric, [0], 3)
    assert [geometric_joint[0][t][0] for t in range(3)] == [
        Fraction(1, 2), Fraction(1, 4), Fraction(1, 8)
    ]
    assert geometric_tail == [Fraction(1, 8)]

    # An unreachable closed hidden component must not invalidate a trace.
    unreachable_trap = [
        [Fraction(7, 10), Fraction(3, 10), Fraction(0)],
        [Fraction(2, 5), Fraction(3, 5), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(1)],
    ]
    assert trace(unreachable_trap, [0, 1]) == [
        [Fraction(7, 10), Fraction(3, 10)],
        [Fraction(2, 5), Fraction(3, 5)],
    ]
    trap_joint, trap_tail = return_time_kernel(unreachable_trap, [0, 1], 3)
    assert trap_joint[0][0] == [Fraction(7, 10), Fraction(3, 10)]
    assert trap_tail == [0, 0]

    # A reachable closed class outside the target is a non-arrival event.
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
    print("PASS: restricted stationary distribution is stationary for every trace")
    print("PASS: joint destination-duration kernel and tail-mass conservation")
    print("PASS: exact strong-lumpability quotient and non-lumpable negative control")
    print("PASS: exact geometric return-time tail fixture")
    print("PASS: stochasticity and first-hit mass conservation in every case")
    print("PASS: explicit non-arrival probability for a reachable closed class")
    print("seed=0x52544C")


if __name__ == "__main__":
    main()
