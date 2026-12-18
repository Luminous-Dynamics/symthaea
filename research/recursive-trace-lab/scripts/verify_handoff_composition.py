#!/usr/bin/env python3
"""Exact-rational oracle for TV error under composed semi-Markov handoffs."""
from fractions import Fraction as F
import random


def tv(a, b):
    keys = set(a) | set(b)
    return sum(abs(a.get(k, F(0)) - b.get(k, F(0))) for k in keys) / 2


def make_kernel(rng, n, durations=(1, 2, 3)):
    outcomes = [(state, duration) for state in range(n) for duration in durations] + [None]
    kernel = []
    for _ in range(n):
        weights = [rng.randrange(0, 5) for _ in outcomes]
        while not sum(weights):
            weights = [rng.randrange(0, 5) for _ in outcomes]
        total = sum(weights)
        kernel.append({
            outcome: F(weight, total)
            for outcome, weight in zip(outcomes, weights) if weight
        })
    return kernel


def row_tv_defect(kernel, approximate):
    return max(tv(kernel[state], approximate[state]) for state in range(len(kernel)))


def compose(initial, kernels):
    # Keys are (state, accumulated_duration), or None for absorbing non-arrival.
    current = {(state, 0): probability for state, probability in initial.items() if probability}
    for kernel in kernels:
        nxt = {}
        for key, mass in current.items():
            if key is None:
                nxt[None] = nxt.get(None, F(0)) + mass
                continue
            state, elapsed = key
            for outcome, probability in kernel[state].items():
                value = mass * probability
                if not value:
                    continue
                if outcome is None:
                    destination = None
                else:
                    next_state, duration = outcome
                    destination = (next_state, elapsed + duration)
                nxt[destination] = nxt.get(destination, F(0)) + value
        current = nxt
    return current


def trial(rng):
    n = rng.randint(2, 5)
    stages = rng.randint(1, 5)
    truth, approximate, epsilons = [], [], []
    for _ in range(stages):
        kernel = make_kernel(rng, n)
        approximation = make_kernel(rng, n)
        truth.append(kernel)
        approximate.append(approximation)
        epsilons.append(row_tv_defect(kernel, approximation))
    weights = [rng.randrange(1, 6) for _ in range(n)]
    total = sum(weights)
    initial = {state: F(weight, total) for state, weight in enumerate(weights)}
    true_law = compose(initial, truth)
    approximate_law = compose(initial, approximate)
    error = tv(true_law, approximate_law)
    bound = min(F(1), sum(epsilons))
    assert error <= bound, (error, bound, epsilons)
    return error, bound


def main():
    rng = random.Random(0xC04B05E)
    max_ratio = F(0)
    for _ in range(2_000):
        error, bound = trial(rng)
        if bound:
            max_ratio = max(max_ratio, error / bound)
        else:
            assert error == 0
    print("PASS: 2,000 exact-rational semi-Markov kernel compositions")
    print("PASS: accumulated duration and absorbing non-arrival mass")
    print(f"maximum observed error / sum(epsilon_i): {float(max_ratio):.6f}")
    print("seed = 0xC04B05E")


if __name__ == "__main__":
    main()
