#!/usr/bin/env python3
"""Reproducible four-state synthetic switching-observer experiment."""
from fractions import Fraction as F
import math
import random
import statistics


def solve(a, b):
    a, b = [r[:] for r in a], [r[:] for r in b]
    n = len(a)
    for c in range(n):
        pivot = next((r for r in range(c, n) if a[r][c]), None)
        if pivot is None:
            raise ValueError("singular matrix")
        a[c], a[pivot] = a[pivot], a[c]
        b[c], b[pivot] = b[pivot], b[c]
        d = a[c][c]
        a[c] = [x / d for x in a[c]]
        b[c] = [x / d for x in b[c]]
        for r in range(n):
            if r == c:
                continue
            factor = a[r][c]
            a[r] = [x - factor * y for x, y in zip(a[r], a[c])]
            b[r] = [x - factor * y for x, y in zip(b[r], b[c])]
    return b


def trace(p, window):
    hidden = [i for i in range(len(p)) if i not in window]
    if not hidden:
        return [[p[i][j] for j in window] for i in window]
    a = [[F(i == j) - p[i][j] for j in hidden] for i in hidden]
    b = [[p[i][j] for j in window] for i in hidden]
    x = solve(a, b)
    return [
        [
            p[window[i]][window[j]]
            + sum(p[window[i]][hidden[k]] * x[k][j] for k in range(len(hidden)))
            for j in range(len(window))
        ]
        for i in range(len(window))
    ]


def expected_steps(p, window):
    hidden = [i for i in range(len(p)) if i not in window]
    if not hidden:
        return [F(1) for _ in window]
    a = [[F(i == j) - p[i][j] for j in hidden] for i in hidden]
    t_hidden = solve(a, [[F(1)] for _ in hidden])
    return [
        F(1) + sum(p[state][hidden[k]] * t_hidden[k][0] for k in range(len(hidden)))
        for state in window
    ]


def entropy(row):
    return -sum(float(x) * math.log2(float(x)) for x in row if x > 0)


def draw(row, rng):
    u, total = rng.random(), 0.0
    for i, p in enumerate(row):
        total += float(p)
        if u < total:
            return i
    return len(row) - 1


def handoff(p, state, window, rng):
    steps = 0
    while state not in window:
        state = draw(p[state], rng)
        steps += 1
        if steps > 100_000:
            raise RuntimeError("handoff bound exceeded")
    return state, steps


def next_return(p, state, window, rng):
    state, steps = draw(p[state], rng), 1
    while state not in window:
        state = draw(p[state], rng)
        steps += 1
        if steps > 100_000:
            raise RuntimeError("return bound exceeded")
    return state, steps


def regimes():
    p0 = [
        [F(0), F(99, 100), F(1, 100), F(0)],
        [F(99, 100), F(0), F(0), F(1, 100)],
        [F(1, 2), F(0), F(0), F(1, 2)],
        [F(0), F(1, 2), F(1, 2), F(0)],
    ]
    perm = [2, 3, 0, 1]
    p1 = [[p0[perm[i]][perm[j]] for j in range(4)] for i in range(4)]
    return [p0, p1]


P = regimes()
FRAMES = [[0, 1], [2, 3]]
TRACES = [[trace(p, w) for w in FRAMES] for p in P]
DURATIONS = [[expected_steps(p, w) for w in FRAMES] for p in P]


def oracle(regime, objective):
    costs = []
    for frame in range(2):
        h = sum(entropy(row) for row in TRACES[regime][frame]) / 2
        t = sum(float(x) for x in DURATIONS[regime][frame]) / 2
        costs.append(h if objective == "visible" else h / t)
    return min(range(2), key=lambda f: costs[f])


def run(method, seed, objective, blocks=100, regime_blocks=5, samples=30, exploration=.25):
    # Separate streams prevent selector exploration from shifting raw transition draws.
    env_rng = random.Random(seed)
    policy_rng = random.Random(seed ^ 0x9E3779B9)
    state, current_frame = 0, 0
    estimates = [[[.5, .5] for _ in range(2)] for _ in range(2)]
    scores = [None, None]
    alpha, force_switch = .35, False
    loss_total = raw_total = handoff_total = visible_total = switches = 0.0
    oracle_selected = 0

    for block in range(blocks):
        regime = (block // regime_blocks) % 2
        p = P[regime]
        if method == "fixed-a":
            selected = 0
        elif method == "fixed-b":
            selected = 1
        elif method == "random":
            selected = policy_rng.randrange(2)
        elif method == "oracle-visible":
            selected = oracle(regime, "visible")
        elif method == "oracle-raw":
            selected = oracle(regime, "raw")
        elif method.startswith("adaptive"):
            if block == 0:
                selected = 0
            elif block == 1:
                selected = 1
            elif force_switch:
                selected, force_switch = 1 - current_frame, False
            elif policy_rng.random() < exploration:
                selected = 1 - current_frame
            else:
                available = [i for i in range(2) if scores[i] is not None]
                selected = min(available, key=lambda i: scores[i]) if available else 1 - current_frame
        else:
            raise ValueError(method)

        if selected != current_frame:
            switches += 1
        current_frame = selected
        window = FRAMES[selected]
        state, handoff_steps = handoff(p, state, window, env_rng)
        handoff_total += handoff_steps
        raw_total += handoff_steps

        block_loss = block_raw = 0.0
        for _ in range(samples):
            source = window.index(state)
            predicted = estimates[selected][source]
            next_state, raw_steps = next_return(p, state, window, env_rng)
            target = window.index(next_state)
            loss = -math.log2(max(predicted[target], 1e-12))
            loss_total += loss
            block_loss += loss
            raw_total += raw_steps
            block_raw += raw_steps
            visible_total += 1
            for j in range(2):
                observed = 1.0 if j == target else 0.0
                estimates[selected][source][j] = .8 * estimates[selected][source][j] + .2 * observed
            state = next_state

        if selected == oracle(regime, objective):
            oracle_selected += 1

        if method.startswith("adaptive"):
            observed_score = block_loss / samples if objective == "visible" else block_loss / max(block_raw + handoff_steps, 1)
            previous = scores[selected]
            if method.startswith("adaptive-change") and previous is not None:
                if observed_score > previous * 1.35 + .02:
                    force_switch = True
            scores[selected] = observed_score if previous is None else (1 - alpha) * previous + alpha * observed_score

    return {
        "loss_visible": loss_total / visible_total,
        "loss_raw": loss_total / raw_total,
        "raw_per_visible": raw_total / visible_total,
        "switches": switches,
        "handoff_per_switch": handoff_total / max(switches, 1),
        "oracle_rate": oracle_selected / blocks,
    }


def bootstrap_ci(values, seed, reps=3000):
    rng, n = random.Random(seed), len(values)
    means = sorted(statistics.mean(values[rng.randrange(n)] for _ in range(n)) for _ in range(reps))
    return means[int(.025 * reps)], means[min(int(.975 * reps), reps - 1)]


def main():
    print("Exact trace-kernel diagnostics")
    for r in range(2):
        for f, name in enumerate(("A", "B")):
            h = sum(entropy(row) for row in TRACES[r][f]) / 2
            t = sum(float(x) for x in DURATIONS[r][f]) / 2
            print(f"  regime={r} frame={name} entropy={h:.6f} raw_steps={t:.6f} entropy/raw={h/t:.6f}")

    methods = [
        "fixed-a", "fixed-b", "random", "oracle-visible", "oracle-raw",
        "adaptive-visible", "adaptive-raw", "adaptive-change-visible", "adaptive-change-raw",
    ]
    seeds = 40
    results = {m: [] for m in methods}
    for seed in range(seeds):
        for method in methods:
            objective = "visible" if "visible" in method else "raw"
            results[method].append(run(method, seed + 10_000, objective))

    print(f"\n{seeds} seeds; 100 blocks; 5 blocks/regime; 30 visible returns/block")
    print("method                    loss/visible loss/raw raw/visible switches handoff/switch oracle-rate")
    for method in methods:
        rows = results[method]
        means = {k: statistics.mean(row[k] for row in rows) for k in rows[0]}
        print(f"{method:25s} {means['loss_visible']:12.4f} {means['loss_raw']:8.4f} "
              f"{means['raw_per_visible']:11.3f} {means['switches']:8.2f} "
              f"{means['handoff_per_switch']:14.2f} {means['oracle_rate']:11.3f}")

    adaptive = results["adaptive-change-visible"]
    print("\nPaired-seed bootstrap deltas: adaptive-change-visible minus fixed")
    for baseline in ("fixed-a", "fixed-b"):
        delta = [a["loss_visible"] - b["loss_visible"] for a, b in zip(adaptive, results[baseline])]
        lo, hi = bootstrap_ci(delta, 0xB007 + len(baseline))
        print(f"  vs {baseline}: mean={statistics.mean(delta):.4f}, 95% CI [{lo:.4f}, {hi:.4f}]")

    print("\nGuardrails: oracle selectors know the hidden regime; this is a small synthetic test,")
    print("not an SOTA comparison or evidence of general cognition.")


if __name__ == "__main__":
    main()
