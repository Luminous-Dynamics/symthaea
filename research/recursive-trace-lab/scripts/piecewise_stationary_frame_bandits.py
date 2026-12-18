#!/usr/bin/env python3
"""Piecewise-stationary bandit baselines for adaptive observer-frame choice.

Counterfactual samples are pre-generated with independent environment streams.
The controller receives only the block-level sample from its selected frame.
"""
from collections import deque
from fractions import Fraction as F
import math
import random
import statistics


def solve(a, b):
    a, b = [row[:] for row in a], [row[:] for row in b]
    n = len(a)
    for col in range(n):
        pivot = next((r for r in range(col, n) if a[r][col] != 0), None)
        if pivot is None:
            raise ValueError("singular system")
        a[col], a[pivot] = a[pivot], a[col]
        b[col], b[pivot] = b[pivot], b[col]
        d = a[col][col]
        a[col] = [x / d for x in a[col]]
        b[col] = [x / d for x in b[col]]
        for r in range(n):
            if r == col:
                continue
            factor = a[r][col]
            a[r] = [x - factor * y for x, y in zip(a[r], a[col])]
            b[r] = [x - factor * y for x, y in zip(b[r], b[col])]
    return b


def trace(p, window):
    hidden = [i for i in range(len(p)) if i not in window]
    if not hidden:
        return [[p[i][j] for j in window] for i in window]
    q = [[p[i][j] for j in hidden] for i in hidden]
    b = [[p[i][j] for j in window] for i in hidden]
    a = [[F(i == j) - q[i][j] for j in range(len(hidden))]
         for i in range(len(hidden))]
    x = solve(a, b)
    return [[p[window[i]][window[j]] + sum(
        p[window[i]][hidden[k]] * x[k][j] for k in range(len(hidden))
    ) for j in range(len(window))] for i in range(len(window))]


def draw(row, rng):
    u, total = rng.random(), 0.0
    for j, value in enumerate(row):
        total += float(value)
        if u < total:
            return j
    return len(row) - 1


def next_return(p, state, window, rng):
    steps = 0
    while True:
        state = draw(p[state], rng)
        steps += 1
        if state in window:
            return state, steps
        if steps > 100_000:
            raise RuntimeError("first-return simulation exceeded safety bound")


def entropy(row):
    return -sum(float(x) * math.log2(float(x)) for x in row if x > 0)


P0 = [
    [F(0), F(99, 100), F(1, 100), F(0)],
    [F(99, 100), F(0), F(0), F(1, 100)],
    [F(1, 2), F(0), F(0), F(1, 2)],
    [F(0), F(1, 2), F(1, 2), F(0)],
]
PERM = [2, 3, 0, 1]
P1 = [[P0[PERM[i]][PERM[j]] for j in range(4)] for i in range(4)]
REGIMES = [P0, P1]
FRAMES = [[0, 1], [2, 3]]
TRACES = [[trace(p, frame) for frame in FRAMES] for p in REGIMES]


def objective_means(objective):
    means = [[0.0, 0.0] for _ in range(2)]
    for regime in range(2):
        for arm in range(2):
            h = sum(entropy(row) for row in TRACES[regime][arm]) / 2
            if objective == "visible":
                means[regime][arm] = h
                continue
            durations = []
            p, window = REGIMES[regime], FRAMES[arm]
            hidden = [i for i in range(4) if i not in window]
            a = [[F(i == j) - p[hidden[i]][hidden[j]]
                  for j in range(len(hidden))] for i in range(len(hidden))]
            t_hidden = solve(a, [[F(1)] for _ in hidden])
            for state in window:
                durations.append(1.0 + sum(
                    float(p[state][hidden[k]]) * float(t_hidden[k][0])
                    for k in range(len(hidden))
                ))
            means[regime][arm] = h / (sum(durations) / len(durations))
    return means


def precompute(seed, blocks, regime_span, samples_per_block):
    """Independent counterfactual arm streams for a bandit evaluation."""
    tapes = [[None for _ in range(blocks)] for _ in range(2)]
    for arm in range(2):
        rng = random.Random((seed + 1) * 1_000_003 + arm * 97_409)
        window, state = FRAMES[arm], FRAMES[arm][0]
        for block in range(blocks):
            regime = (block // regime_span) % 2
            p, kernel = REGIMES[regime], TRACES[regime][arm]
            total_loss, total_steps = 0.0, 0
            for _ in range(samples_per_block):
                source = window.index(state)
                nxt, steps = next_return(p, state, window, rng)
                target = window.index(nxt)
                probability = float(kernel[source][target])
                if probability <= 0.0:
                    raise AssertionError("sampled transition has zero trace probability")
                total_loss += -math.log2(probability)
                total_steps += steps
                state = nxt
            tapes[arm][block] = {
                "visible": total_loss / samples_per_block,
                "raw": total_loss / total_steps,
                "raw_per_visible": total_steps / samples_per_block,
                "regime": regime,
            }
    return tapes


class SlidingWindowUCB:
    def __init__(self, window, range_bound):
        self.history = [deque(maxlen=window), deque(maxlen=window)]
        self.range_bound = range_bound

    def select(self, t):
        for arm in range(2):
            if not self.history[arm]:
                return arm
        scores = []
        for arm in range(2):
            values = self.history[arm]
            bonus = self.range_bound * math.sqrt(
                2.0 * math.log(max(t, 2)) / len(values)
            )
            scores.append(statistics.mean(values) - bonus)
        return min(range(2), key=lambda arm: scores[arm])

    def update(self, arm, cost):
        self.history[arm].append(cost)


class DiscountedUCB:
    def __init__(self, discount, range_bound):
        self.discount, self.range_bound = discount, range_bound
        self.weight, self.sums = [0.0, 0.0], [0.0, 0.0]

    def select(self, t):
        for arm in range(2):
            if self.weight[arm] < 1e-9:
                return arm
        scores = []
        for arm in range(2):
            mean = self.sums[arm] / self.weight[arm]
            bonus = self.range_bound * math.sqrt(
                2.0 * math.log(max(t, 2)) / max(self.weight[arm], 1e-9)
            )
            scores.append(mean - bonus)
        return min(range(2), key=lambda arm: scores[arm])

    def update(self, arm, cost):
        for j in range(2):
            self.weight[j] *= self.discount
            self.sums[j] *= self.discount
        self.weight[arm] += 1.0
        self.sums[arm] += cost


class ChangeDetectSlidingWindowUCB:
    """Transparent one-sided loss-change heuristic plus windowed UCB reset.

    This is not a named implementation of a published CUSUM-UCB algorithm.
    """
    def __init__(self, window, delta, threshold, range_bound):
        self.window, self.delta, self.threshold = window, delta, threshold
        self.range_bound = range_bound
        self.history = [deque(maxlen=window), deque(maxlen=window)]
        self.baseline, self.cumulative = [None, None], [0.0, 0.0]
        self.force_arm = None

    def select(self, t):
        if self.force_arm is not None:
            arm, self.force_arm = self.force_arm, None
            return arm
        for arm in range(2):
            if not self.history[arm]:
                return arm
        scores = []
        for arm in range(2):
            values = self.history[arm]
            bonus = self.range_bound * math.sqrt(
                2.0 * math.log(max(t, 2)) / len(values)
            )
            scores.append(statistics.mean(values) - bonus)
        return min(range(2), key=lambda arm: scores[arm])

    def update(self, arm, cost):
        old = self.baseline[arm]
        detected = False
        if old is not None:
            self.cumulative[arm] = max(
                0.0, self.cumulative[arm] + cost - old - self.delta
            )
            detected = self.cumulative[arm] > self.threshold
        self.baseline[arm] = cost if old is None else 0.8 * old + 0.2 * cost
        if detected:
            self.history = [
                deque(maxlen=self.window), deque(maxlen=self.window)
            ]
            self.history[arm].append(cost)
            self.cumulative = [0.0, 0.0]
            self.force_arm = 1 - arm
            self.baseline = [None, None]
            self.baseline[arm] = cost
        else:
            self.history[arm].append(cost)


def run_controller(name, tapes, means, objective, blocks, regime_span, seed):
    rng = random.Random(seed ^ 0x52544C)
    range_bound = 7.0
    if name.startswith("swucb-"):
        controller = SlidingWindowUCB(int(name.split("-")[1]), range_bound)
    elif name.startswith("ducb-"):
        controller = DiscountedUCB(float(name.split("-")[1]), range_bound)
    elif name.startswith("cdsw-"):
        _, window, delta, threshold = name.split("-")
        controller = ChangeDetectSlidingWindowUCB(
            int(window), float(delta), float(threshold), range_bound
        )
    else:
        controller = None

    current = 0
    realized_cost = expected_regret = raw_per_visible = 0.0
    switches, arm_counts = 0, [0, 0]
    for t in range(blocks):
        regime = (t // regime_span) % 2
        if name == "fixed-a":
            arm = 0
        elif name == "fixed-b":
            arm = 1
        elif name == "random":
            arm = rng.randrange(2)
        elif name == "oracle":
            arm = min(range(2), key=lambda j: means[regime][j])
        else:
            arm = controller.select(t + 1)

        switches += int(arm != current)
        current = arm
        arm_counts[arm] += 1
        sample = tapes[arm][t]
        cost = sample[objective]
        realized_cost += cost
        expected_regret += means[regime][arm] - min(means[regime])
        raw_per_visible += sample["raw_per_visible"]
        if controller is not None:
            controller.update(arm, cost)

    return {
        "realized_cost": realized_cost / blocks,
        "dynamic_regret": expected_regret / blocks,
        "raw_per_visible": raw_per_visible / blocks,
        "switches": switches,
        "arm_a_rate": arm_counts[0] / blocks,
    }


def main():
    blocks, regime_span, samples, seeds = 200, 10, 30, 60
    methods = [
        "fixed-a", "fixed-b", "random", "oracle",
        "swucb-5", "swucb-10", "swucb-20", "swucb-40",
        "ducb-0.90", "ducb-0.95", "ducb-0.98",
        "cdsw-20-0.02-0.50", "cdsw-20-0.002-0.025",
    ]
    summary = {
        objective: {method: [] for method in methods}
        for objective in ("visible", "raw")
    }
    for objective in ("visible", "raw"):
        means = objective_means(objective)
        for seed in range(seeds):
            tapes = precompute(seed + 202_612_17, blocks, regime_span, samples)
            for method in methods:
                summary[objective][method].append(run_controller(
                    method, tapes, means, objective, blocks, regime_span,
                    seed + 70_001
                ))

    print(f"Piecewise-stationary frame bandit: {seeds} seeds, {blocks} blocks, "
          f"regime span={regime_span}, {samples} visible returns/block")
    print("Each method receives only the selected arm's sampled block feedback.")
    for objective in ("visible", "raw"):
        print(f"\nObjective: {objective} loss")
        print("method       realized_cost  dynamic_regret  switches  mean_raw/visible  A_rate")
        for method in methods:
            rows = summary[objective][method]
            avg = {
                key: statistics.mean(row[key] for row in rows)
                for key in rows[0]
            }
            print(f"{method:12s} {avg['realized_cost']:14.5f} "
                  f"{avg['dynamic_regret']:15.5f} {avg['switches']:9.2f} "
                  f"{avg['raw_per_visible']:17.3f} {avg['arm_a_rate']:7.3f}")

    print("\nGuardrails: oracle uses hidden regime; this bandit abstraction charges no")
    print("explicit cross-frame handoff duration or switching cost. The companion")
    print("Switching Frame Lab retains explicit handoff dynamics. These are bandit")
    print("baselines, not full HRL/QSO/STAC comparisons or SOTA claims.")


if __name__ == "__main__":
    main()
