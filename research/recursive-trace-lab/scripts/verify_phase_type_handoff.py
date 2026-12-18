#!/usr/bin/env python3
"""Exact-rational oracle for RTL compact phase-type first-hit handoffs."""
from fractions import Fraction as F
import random


def solve(a, b):
    """Gauss-Jordan solve for A X=B over exact Fractions."""
    n = len(a)
    m = len(b[0]) if n else 0
    if n == 0:
        return []
    augmented = [list(a[i]) + list(b[i]) for i in range(n)]
    for column in range(n):
        pivot = next(
            (row for row in range(column, n) if augmented[row][column] != 0),
            None,
        )
        if pivot is None:
            raise ArithmeticError("transient phase block unexpectedly singular")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        diagonal = augmented[column][column]
        augmented[column] = [value / diagonal for value in augmented[column]]
        for row in range(n):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor:
                augmented[row] = [
                    x - factor * y for x, y in zip(augmented[row], augmented[column])
                ]
    return [row[n:n + m] for row in augmented]


def factor_phase_type(p, target):
    n, m = len(p), len(target)
    target_column = {state: column for column, state in enumerate(target)}

    predecessors = [[] for _ in range(n)]
    for state in range(n):
        for successor, probability in enumerate(p[state]):
            if probability:
                predecessors[successor].append(state)

    can_reach = set(target)
    frontier = list(target)
    while frontier:
        state = frontier.pop()
        for predecessor in predecessors[state]:
            if predecessor not in can_reach:
                can_reach.add(predecessor)
                frontier.append(predecessor)

    transient_states = [
        state for state in range(n)
        if state not in target_column and state in can_reach
    ]
    non_reaching_states = [
        state for state in range(n)
        if state not in target_column and state not in can_reach
    ]
    r = len(transient_states)

    q = [[p[state][successor] for successor in transient_states]
         for state in transient_states]
    b = [[p[state][successor] for successor in target]
         for state in transient_states]
    c = [[sum(p[state][successor] for successor in non_reaching_states)]
         for state in transient_states]

    # Target starts are already absorbed at t=0; their post-hit transitions
    # must not be counted again in a first-hit law.
    a = [[F(0) for _ in range(r)] for _ in range(n)]
    d = [[F(0) for _ in range(m)] for _ in range(n)]
    u = [F(0) for _ in range(n)]
    for start in range(n):
        if start in target_column:
            continue
        a[start] = [p[start][state] for state in transient_states]
        d[start] = [p[start][state] for state in target]
        u[start] = sum(p[start][state] for state in non_reaching_states)

    for row in range(r):
        assert sum(q[row]) + sum(b[row]) + c[row][0] == 1
    for start in range(n):
        if start not in target_column:
            assert sum(a[start]) + sum(d[start]) + u[start] == 1

    if r:
        system = [
            [F(int(row == column)) - q[row][column] for column in range(r)]
            for row in range(r)
        ]
        eventual_r = solve(system, b)
        non_arrival_r = solve(system, c)
    else:
        eventual_r = []
        non_arrival_r = []

    eventual = [[F(0) for _ in range(m)] for _ in range(n)]
    never = [F(0) for _ in range(n)]
    for start in range(n):
        if start in target_column:
            eventual[start][target_column[start]] = F(1)
            continue
        for destination in range(m):
            eventual[start][destination] = d[start][destination] + sum(
                a[start][phase] * eventual_r[phase][destination]
                for phase in range(r)
            )
        never[start] = u[start] + sum(
            a[start][phase] * non_arrival_r[phase][0]
            for phase in range(r)
        )
        assert sum(eventual[start]) + never[start] == 1

    return {
        "target_column": target_column,
        "transient_states": transient_states,
        "Q": q,
        "B": b,
        "C": c,
        "A": a,
        "D": d,
        "u": u,
        "eventual": eventual,
        "never": never,
    }


def phase_at(factor, time):
    n = len(factor["A"])
    m = len(factor["D"][0]) if factor["D"] else len(factor["target_column"])
    r = len(factor["transient_states"])
    out = [[F(0) for _ in range(m)] for _ in range(n)]

    if time == 0:
        for state, column in factor["target_column"].items():
            out[state][column] = F(1)
        return out
    if time == 1:
        return [row[:] for row in factor["D"]]

    mass = [row[:] for row in factor["A"]]
    for _ in range(time - 2):
        next_mass = [[F(0) for _ in range(r)] for _ in range(n)]
        for start in range(n):
            for source_phase in range(r):
                for destination_phase in range(r):
                    next_mass[start][destination_phase] += (
                        mass[start][source_phase]
                        * factor["Q"][source_phase][destination_phase]
                    )
        mass = next_mass

    for start in range(n):
        for phase in range(r):
            for destination in range(m):
                out[start][destination] += (
                    mass[start][phase] * factor["B"][phase][destination]
                )
    return out


def enumerate_first_hit(p, target, horizon):
    n, m = len(p), len(target)
    target_column = {state: column for column, state in enumerate(target)}
    joint = [
        [[F(0) for _ in range(m)] for _ in range(horizon + 1)]
        for _ in range(n)
    ]
    for start in range(n):
        if start in target_column:
            joint[start][0][target_column[start]] = F(1)
            continue
        current = [F(0) for _ in range(n)]
        current[start] = F(1)
        for time in range(1, horizon + 1):
            next_mass = [F(0) for _ in range(n)]
            for state, mass in enumerate(current):
                if not mass:
                    continue
                for successor, probability in enumerate(p[state]):
                    value = mass * probability
                    if not value:
                        continue
                    if successor in target_column:
                        joint[start][time][target_column[successor]] += value
                    else:
                        next_mass[successor] += value
            current = next_mass
    return joint


def one_trial(rng):
    n = rng.randint(2, 7)
    p = []
    for _ in range(n):
        weights = [rng.randrange(0, 6) for _ in range(n)]
        while not sum(weights):
            weights = [rng.randrange(0, 6) for _ in range(n)]
        denominator = sum(weights)
        p.append([F(weight, denominator) for weight in weights])

    target = rng.sample(range(n), rng.randint(1, n))
    phase = factor_phase_type(p, target)
    for horizon in range(8):
        enumerated = enumerate_first_hit(p, target, horizon)
        for time in range(horizon + 1):
            predicted = phase_at(phase, time)
            for start in range(n):
                assert predicted[start] == enumerated[start][time], (
                    target, horizon, time, start,
                    predicted[start], enumerated[start][time],
                )
        for start in range(n):
            observed = [
                sum(enumerated[start][time][destination]
                    for time in range(horizon + 1))
                for destination in range(len(target))
            ]
            late = [
                phase["eventual"][start][destination] - observed[destination]
                for destination in range(len(target))
            ]
            assert all(value >= 0 for value in late)
            assert sum(observed) + sum(late) + phase["never"][start] == 1
    return n


def main():
    rng = random.Random(0xFA5E)
    cases = 2_500
    checked_starts = sum(one_trial(rng) for _ in range(cases))
    print(f"PASS: {cases:,} exact-rational kernels")
    print(f"PASS: {checked_starts:,} start-state instances; all target orders; horizons 0..7")
    print("PASS: A*Q^(t-2)*B matches exact first-hit path enumeration")
    print("PASS: Q row mass + B + non-arrival absorption C = 1")
    print("PASS: eventual target mass + never-arrival mass = 1")
    print("seed = 0xFA5E")


if __name__ == "__main__":
    main()
