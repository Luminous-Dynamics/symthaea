#!/usr/bin/env python3
"""Seeded exact-rational and metamorphic checks for first-return profiles."""
from fractions import Fraction
import random


def profile(p, observer, horizon):
    hidden = [s for s in range(len(p)) if s not in observer]
    a = len(observer)
    mass = [[p[s][h] for h in hidden] for s in observer]
    ret = [[[p[s][d] for d in observer] for s in observer]]
    unresolved = [[sum(row) for row in mass]]
    for _ in range(1, horizon):
        r_now = [[Fraction(0) for _ in observer] for _ in observer]
        h_next = [[Fraction(0) for _ in hidden] for _ in observer]
        for i in range(a):
            for hi, h in enumerate(hidden):
                for j, d in enumerate(observer):
                    r_now[i][j] += mass[i][hi] * p[h][d]
                for hj, h2 in enumerate(hidden):
                    h_next[i][hj] += mass[i][hi] * p[h][h2]
        mass = h_next
        ret.append(r_now)
        unresolved.append([sum(row) for row in mass])
    return ret, unresolved


def random_chain(rng, n):
    rows = []
    for _ in range(n):
        weights = [rng.randrange(0, 6) for _ in range(n)]
        if sum(weights) == 0:
            weights[rng.randrange(n)] = 1
        total = sum(weights)
        rows.append([Fraction(w, total) for w in weights])
    return rows


def permute_chain(p, order):
    return [[p[i][j] for j in order] for i in order]


def check_case(p, observer, horizon):
    ret, unresolved = profile(p, observer, horizon)
    for i in range(len(observer)):
        cumulative = Fraction(0)
        for t in range(horizon):
            cumulative += sum(ret[t][i])
            assert cumulative + unresolved[t][i] == 1

    rev = list(reversed(observer))
    ret_rev, unrev = profile(p, rev, horizon)
    for t in range(horizon):
        for i in range(len(observer)):
            for j in range(len(observer)):
                assert ret_rev[t][i][j] == ret[t][len(observer)-1-i][len(observer)-1-j]
            assert unrev[t][i] == unresolved[t][len(observer)-1-i]

    perm = list(range(len(p)))
    random.Random(1000 + len(p) + horizon).shuffle(perm)
    inverse = {old: new for new, old in enumerate(perm)}
    r_perm, u_perm = profile(permute_chain(p, perm),
                              [inverse[s] for s in observer], horizon)
    assert r_perm == ret and u_perm == unresolved
    return sum(len(m) * len(m[0]) for m in ret)


def main():
    rng = random.Random(20261217)
    cases = cells = 0
    for n in range(2, 7):
        for _ in range(80):
            p = random_chain(rng, n)
            observer = rng.sample(range(n), rng.randrange(1, n + 1))
            cells += check_case(p, observer, rng.randrange(1, 10))
            cases += 1
    print({
        "seed": 20261217,
        "random_exact_models": cases,
        "first_return_cells_checked": cells,
        "properties": ["exact_mass_conservation",
                       "observer_order_permutation",
                       "state_relabeling_invariance"],
        "status": "PASS",
    })


if __name__ == "__main__":
    main()
