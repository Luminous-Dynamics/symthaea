#!/usr/bin/env python3
"""Dirichlet-mixture confidence sequence for categorical transition rows.

For a fixed categorical row p and a Dirichlet(a) mixture q, the process
M_t(p) = integral L_t(q) dDirichlet_a(q) / L_t(p)
is a nonnegative mean-one martingale under p. Ville's inequality gives a
time-uniform confidence sequence. The script converts the resulting joint
simplex region into a conservative total-variation radius by maximizing
p(A)-p_hat(A) over all nontrivial outcome subsets A.

The finite candidate-row family is handled with Bonferroni. This is a
reference categorical-row CS, not a replacement for MDP-value confidence
sequences or a full adaptive-control proof.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

PRIOR_MASS = 0.5
FAMILY_ALPHA = 0.05
FAMILY_SIZE = 9
SEED = 0xC05E2026

def require(ok: bool, message: str) -> None:
    if not ok:
        raise AssertionError(message)

def log_beta_counts(counts: tuple[int, ...], prior: float = PRIOR_MASS) -> float:
    k = len(counts)
    total = sum(counts)
    return (
        sum(math.lgamma(c + prior) for c in counts)
        - math.lgamma(total + k * prior)
        - k * math.lgamma(prior)
        + math.lgamma(k * prior)
    )

def log_mixture_e_value(
    counts: tuple[int, ...],
    null_probabilities: tuple[float, ...],
    prior: float = PRIOR_MASS,
) -> float:
    require(len(counts) == len(null_probabilities), "dimension mismatch")
    require(all(c >= 0 for c in counts), "negative categorical count")
    require(all(p >= 0.0 and math.isfinite(p) for p in null_probabilities),
            "invalid null probability")
    require(abs(sum(null_probabilities) - 1.0) <= 1e-12, "null row not normalized")
    log_likelihood = 0.0
    for count, probability in zip(counts, null_probabilities):
        if count == 0:
            continue
        if probability == 0.0:
            return math.inf
        log_likelihood += count * math.log(probability)
    return log_beta_counts(counts, prior) - log_likelihood

def log_group_max_likelihood(
    subset_counts: tuple[int, ...],
    complement_counts: tuple[int, ...],
    x: float,
) -> float:
    count_a = sum(subset_counts)
    count_b = sum(complement_counts)
    total = count_a + count_b
    if not (0.0 <= x <= 1.0):
        return -math.inf
    if count_a and x <= 0.0:
        return -math.inf
    if count_b and x >= 1.0:
        return -math.inf
    value = 0.0
    if count_a:
        value += count_a * math.log(x)
        value += sum(c * math.log(c / count_a) for c in subset_counts if c)
    if count_b:
        value += count_b * math.log1p(-x)
        value += sum(c * math.log(c / count_b) for c in complement_counts if c)
    return value

def bisect_decreasing_root(function, lo: float, hi: float, threshold: float) -> float:
    """Solve f(x)=threshold for decreasing f on [lo,hi], f(lo)>=L>=f(hi)."""
    f_lo, f_hi = function(lo), function(hi)
    require(f_lo >= threshold - 1e-12, "left endpoint is below confidence threshold")
    require(f_hi <= threshold + 1e-12, "right endpoint is above confidence threshold")
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if function(mid) >= threshold:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0

def dirichlet_mixture_tv_radius(
    counts: tuple[int, ...],
    family_alpha: float = FAMILY_ALPHA,
    family_size: int = FAMILY_SIZE,
    prior: float = PRIOR_MASS,
) -> dict:
    """Return a conservative TV radius for the time-uniform simplex CS.

    For each outcome subset A, the CS condition implies a lower bound on the
    maximized multinomial log likelihood at x=p(A). Its upper feasible x is
    found by bisection. TV(p,p_hat)=max_A[p(A)-p_hat(A)], so max over subsets
    yields an enclosing TV ball.
    """
    k = len(counts)
    n = sum(counts)
    require(k >= 2, "at least two outcomes are required")
    require(all(isinstance(c, int) and not isinstance(c, bool) and c >= 0
                for c in counts), "counts must be nonnegative integers")
    require(n > 0, "at least one sample is required")
    require(0.0 < family_alpha < 1.0 and family_size >= 1, "invalid family correction")

    row_alpha = family_alpha / family_size
    log_marginal = log_beta_counts(counts, prior)
    # log M_t(p) <= log(1/row_alpha) iff log L_t(p) >= this threshold.
    threshold = log_marginal + math.log(row_alpha)
    empirical = tuple(c / n for c in counts)
    max_log_likelihood = sum(c * math.log(c / n) for c in counts if c)

    if max_log_likelihood < threshold - 1e-12:
        return {
            "radius": 1.0,
            "empty_confidence_set": True,
            "worst_subset": None,
            "row_alpha": row_alpha,
            "log_mixture_marginal": log_marginal,
        }

    worst_radius = 0.0
    worst_subset: tuple[int, ...] | None = None
    worst_upper = 0.0
    worst_empirical = 0.0

    # Enumerating subsets is practical for small handoff alphabets. For large
    # alphabets use a dedicated convex optimizer or a sharper analytical bound.
    for subset_size in range(1, k):
        for subset in itertools.combinations(range(k), subset_size):
            chosen = set(subset)
            subset_counts = tuple(counts[i] for i in subset)
            complement_counts = tuple(counts[i] for i in range(k) if i not in chosen)
            count_a = sum(subset_counts)
            mode = count_a / n
            function = lambda x, a=subset_counts, b=complement_counts: (
                log_group_max_likelihood(a, b, x)
            )
            if function(mode) < threshold - 1e-12:
                return {
                    "radius": 1.0,
                    "empty_confidence_set": True,
                    "worst_subset": list(subset),
                    "row_alpha": row_alpha,
                    "log_mixture_marginal": log_marginal,
                }
            if count_a == n:
                upper = 1.0
            else:
                upper = bisect_decreasing_root(function, mode, 1.0 - 1e-15, threshold)
            empirical_mass = sum(empirical[i] for i in subset)
            deviation = max(0.0, upper - empirical_mass)
            if deviation > worst_radius:
                worst_radius = deviation
                worst_subset = subset
                worst_upper = upper
                worst_empirical = empirical_mass

    return {
        "radius": min(1.0, worst_radius),
        "empty_confidence_set": False,
        "worst_subset": list(worst_subset) if worst_subset is not None else [],
        "worst_subset_upper_mass": worst_upper,
        "worst_subset_empirical_mass": worst_empirical,
        "row_alpha": row_alpha,
        "log_mixture_marginal": log_marginal,
    }

def weissman_tv_radius(n: int, k: int, family_size: int, alpha: float) -> float:
    factor = (2 ** k) - 2
    return min(1.0, math.nextafter(
        math.sqrt(math.log(factor * family_size / alpha) / (2.0 * n)) + 1e-12,
        math.inf,
    ))

def alpha_spent(epoch_alpha: float, epoch: int) -> float:
    return epoch_alpha * 6.0 / (math.pi ** 2 * epoch ** 2)

def exact_optional_stopping_error(
    true_probabilities: tuple[Fraction, ...],
    family_alpha: float,
    family_size: int,
    horizon: int,
) -> Fraction:
    """Exact DP probability that the true row is ever excluded by horizon."""
    k = len(true_probabilities)
    row_alpha = family_alpha / family_size
    log_limit = math.log(1.0 / row_alpha)
    survivors: dict[tuple[int, ...], Fraction] = {(0,) * k: Fraction(1, 1)}
    ever_rejected = Fraction(0, 1)
    for _time in range(1, horizon + 1):
        next_survivors: defaultdict[tuple[int, ...], Fraction] = defaultdict(Fraction)
        for counts, mass in survivors.items():
            for outcome, probability in enumerate(true_probabilities):
                if probability == 0:
                    continue
                new_counts = list(counts)
                new_counts[outcome] += 1
                key = tuple(new_counts)
                path_mass = mass * probability
                log_e = log_mixture_e_value(key, tuple(float(p) for p in true_probabilities))
                if log_e >= log_limit:
                    ever_rejected += path_mass
                else:
                    next_survivors[key] += path_mass
        survivors = dict(next_survivors)
    return ever_rejected

def sample_counts(
    rng: random.Random,
    probabilities: tuple[float, ...],
    n: int,
) -> tuple[int, ...]:
    draws = rng.choices(range(len(probabilities)), weights=probabilities, k=n)
    return tuple(draws.count(i) for i in range(len(probabilities)))

def width_comparison() -> dict:
    distributions = {
        "balanced_binary": (0.5, 0.5),
        "skewed_binary": (0.9, 0.1),
        "balanced_ternary": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        "rare_ternary": (0.90, 0.09, 0.01),
    }
    sample_sizes = (30, 100, 400, 1_000, 10_000)
    result = {}
    for name, probabilities in distributions.items():
        rows = {}
        for n in sample_sizes:
            # Counts close to the true mean make the shape comparison stable;
            # seeded stochastic replicates are reported separately in script.
            expected = tuple(int(round(p * n)) for p in probabilities)
            expected = list(expected)
            expected[-1] += n - sum(expected)
            counts = tuple(expected)
            cs = dirichlet_mixture_tv_radius(counts)
            fixed = weissman_tv_radius(n, len(counts), FAMILY_SIZE, FAMILY_ALPHA)
            spent = weissman_tv_radius(
                n, len(counts), FAMILY_SIZE, alpha_spent(FAMILY_ALPHA, 100)
            )
            rows[str(n)] = {
                "counts_at_nearest_expected_values": list(counts),
                "dirichlet_mixture_cs_tv_radius": cs["radius"],
                "weissman_fixed_time_tv_radius": fixed,
                "weissman_alpha_spent_epoch_100_tv_radius": spent,
                "mixture_cs_empty": cs["empty_confidence_set"],
            }
        result[name] = rows
    return result

def self_test() -> dict:
    alpha_binary = exact_optional_stopping_error(
        (Fraction(1, 2), Fraction(1, 2)), FAMILY_ALPHA, FAMILY_SIZE, 10
    )
    alpha_ternary = exact_optional_stopping_error(
        (Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)),
        FAMILY_ALPHA,
        FAMILY_SIZE,
        8,
    )
    require(float(alpha_binary) <= FAMILY_ALPHA / FAMILY_SIZE + 1e-12,
            "binary anytime coverage exceeds its row alpha")
    require(float(alpha_ternary) <= FAMILY_ALPHA / FAMILY_SIZE + 1e-12,
            "ternary anytime coverage exceeds its row alpha")

    for probs in ((0.5, 0.5), (0.9, 0.1), (1/3, 1/3, 1/3), (0.9, 0.09, 0.01)):
        rng = random.Random(SEED + len(probs))
        counts = sample_counts(rng, probs, 2_000)
        confidence = dirichlet_mixture_tv_radius(counts)
        require(0.0 <= confidence["radius"] <= 1.0, "TV radius out of range")

    # Explicit sanity: singleton support at n=50 should produce a nontrivial
    # confidence region, not the invalid-empty-set case.
    vertex = dirichlet_mixture_tv_radius((50, 0, 0))
    require(not vertex["empty_confidence_set"] and 0.0 < vertex["radius"] < 0.5,
            "vertex distribution fixture is malformed")

    return {
        "status": "PASS",
        "binary_exact_anytime_false_exclusion_probability_horizon_10": str(alpha_binary),
        "binary_row_alpha": FAMILY_ALPHA / FAMILY_SIZE,
        "ternary_exact_anytime_false_exclusion_probability_horizon_8": str(alpha_ternary),
        "ternary_row_alpha": FAMILY_ALPHA / FAMILY_SIZE,
        "vertex_distribution_radius_n50": vertex["radius"],
        "width_comparison": width_comparison(),
    }

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = self_test()
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")

if __name__ == "__main__":
    main()
