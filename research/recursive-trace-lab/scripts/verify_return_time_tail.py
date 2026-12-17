#!/usr/bin/env python3
"""Exact-rational oracle for first-return time/destination tails."""
from fractions import Fraction as F
import random


def solve(a, b):
    n = len(a)
    m = len(b[0]) if n else 0
    augmented = [list(a[i]) + list(b[i]) for i in range(n)]
    for column in range(n):
        pivot = next((row for row in range(column, n) if augmented[row][column] != 0), None)
        if pivot is None:
            raise ArithmeticError("hidden block is not transient")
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


def trial(rng):
    n = rng.randint(2, 6)
    visible = sorted(rng.sample(range(n), rng.randint(1, n)))
    visible_set = set(visible)
    hidden = [state for state in range(n) if state not in visible_set]
    transition = []
    for state in range(n):
        weights = [rng.randrange(0, 5) for _ in range(n)]
        if state in hidden:
            weights[rng.choice(visible)] += 1
        while not sum(weights):
            weights = [rng.randrange(0, 5) for _ in range(n)]
        denominator = sum(weights)
        transition.append([F(value, denominator) for value in weights])

    m, h = len(visible), len(hidden)
    if h:
        system = [
            [F(int(i == j)) - transition[hidden[i]][hidden[j]] for j in range(h)]
            for i in range(h)
        ]
        rhs = [
            [transition[hidden[i]][visible[j]] for j in range(m)]
            for i in range(h)
        ]
        hidden_to_visible = solve(system, rhs)
    else:
        hidden_to_visible = []

    trace = [
        [transition[visible[i]][visible[j]] for j in range(m)]
        for i in range(m)
    ]
    for i in range(m):
        for k in range(h):
            for j in range(m):
                trace[i][j] += (
                    transition[visible[i]][hidden[k]] * hidden_to_visible[k][j]
                )

    for horizon in (1, 2, 4, 7):
        joint = [[[F(0) for _ in range(m)] for _ in range(horizon)] for _ in range(m)]
        for i in range(m):
            source = visible[i]
            for j in range(m):
                joint[i][0][j] = transition[source][visible[j]]
            if h:
                mass = [transition[source][state] for state in hidden]
                for time in range(2, horizon + 1):
                    for j in range(m):
                        joint[i][time - 1][j] = sum(
                            mass[k] * transition[hidden[k]][visible[j]]
                            for k in range(h)
                        )
                    if time < horizon:
                        mass = [
                            sum(
                                mass[k] * transition[hidden[k]][hidden[z]]
                                for k in range(h)
                            )
                            for z in range(h)
                        ]
            for j in range(m):
                observed = sum(joint[i][t][j] for t in range(horizon))
                tail = trace[i][j] - observed
                assert tail >= 0, (tail, i, j, visible, horizon)
            observed_total = sum(sum(by_destination) for by_destination in joint[i])
            tail_total = sum(
                trace[i][j] - sum(joint[i][t][j] for t in range(horizon))
                for j in range(m)
            )
            assert observed_total + tail_total == 1
            assert tail_total >= 0
    return n


def main():
    rng = random.Random(0x7A11D357)
    total = sum(trial(rng) for _ in range(2_000))
    print("PASS: 2,000 exact-rational transient-hidden kernels")
    print("PASS: all visible starts/destinations; horizons 1, 2, 4, 7")
    print("PASS: destination-resolved late-return mass equals exact trace residual")
    print(f"checked base-state instances: {total}")
    print("seed = 0x7A11D357")


if __name__ == "__main__":
    main()
