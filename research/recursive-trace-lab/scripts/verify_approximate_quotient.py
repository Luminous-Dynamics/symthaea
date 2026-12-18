#!/usr/bin/env python3
"""Independent path-law oracle for RTL approximate quotient TV certificates."""
import random


def tv(a, b):
    return 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b))


def abstract_path_law(P, owner, start, horizon):
    joint = {(start, (owner[start],)): 1.0}
    for _ in range(horizon):
        nxt = {}
        for (state, path), mass in joint.items():
            for dest, probability in enumerate(P[state]):
                if probability:
                    key = (dest, path + (owner[dest],))
                    nxt[key] = nxt.get(key, 0.0) + mass * probability
        joint = nxt
    out = {}
    for (_, path), mass in joint.items():
        out[path] = out.get(path, 0.0) + mass
    return out


def quotient_path_law(Q, start_block, horizon):
    law = {(start_block,): 1.0}
    for _ in range(horizon):
        nxt = {}
        for path, mass in law.items():
            for dest, probability in enumerate(Q[path[-1]]):
                if probability:
                    key = path + (dest,)
                    nxt[key] = nxt.get(key, 0.0) + mass * probability
        law = nxt
    return law


def trial(rng):
    n = rng.randint(2, 7)
    P = []
    for _ in range(n):
        row = [rng.random() for _ in range(n)]
        total = sum(row)
        P.append([x / total for x in row])
    block_count = rng.randint(1, n)
    owner = [rng.randrange(block_count) for _ in range(n)]
    for i in range(block_count):
        owner[i] = i
    blocks = [[s for s in range(n) if owner[s] == i] for i in range(block_count)]
    rows = []
    for s in range(n):
        q = [0.0] * block_count
        for z, p in enumerate(P[s]):
            q[owner[z]] += p
        rows.append(q)
    epsilon = 0.0
    for block in blocks:
        for x in block:
            for y in block:
                epsilon = max(epsilon, 0.5 * sum(abs(a-b) for a,b in zip(rows[x], rows[y])))
    Q = [[sum(rows[s][j] for s in block) / len(block) for j in range(block_count)]
         for block in blocks]
    for start in range(n):
        for horizon in range(1, 5):
            original = abstract_path_law(P, owner, start, horizon)
            quotient = quotient_path_law(Q, owner[start], horizon)
            error = tv(original, quotient)
            if error > min(1.0, horizon * epsilon) + 1e-10:
                raise AssertionError((start, horizon, epsilon, error))
    return epsilon


def main():
    rng = random.Random(0xA770A7E)
    eps = max(trial(rng) for _ in range(10_000))
    print("PASS: 10,000 kernels; every start state; horizons 1..4")
    print(f"largest sampled one-step TV defect: {eps:.12f}")


if __name__ == "__main__":
    main()
