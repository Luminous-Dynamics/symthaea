#!/usr/bin/env python3
"""Independent exact reference for history-conditional evidence updates.

Uses only the Python standard library. Run:
  python3 reference/history_conditional_reference.py
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import exp, log
from typing import Mapping, Sequence


@dataclass(frozen=True)
class Signal:
    channel: str
    outcome: str


@dataclass(frozen=True)
class Row:
    channel: str
    prefix: tuple[Signal, ...]
    outcomes: Mapping[str, Mapping[str, float]]


def posterior(prior: Mapping[str, float], observed: Sequence[Signal], rows: Sequence[Row]):
    states = set(prior)
    if not states or any(not (0.0 <= p <= 1.0) for p in prior.values()):
        raise ValueError("invalid prior")
    if abs(sum(prior.values()) - 1.0) > 1e-12:
        raise ValueError("prior mass is not normalized")
    keys = set()
    for row in rows:
        key = (row.channel, row.prefix)
        if key in keys:
            raise ValueError("duplicate conditional row")
        keys.add(key)
        if not row.outcomes:
            raise ValueError("empty outcome alphabet")
        for state in states:
            probabilities = [outcome[state] for outcome in row.outcomes.values()]
            if any(not (0.0 <= p <= 1.0) for p in probabilities):
                raise ValueError("invalid conditional probability")
            if abs(sum(probabilities) - 1.0) > 1e-12:
                raise ValueError("conditional outcome mass is not normalized")

    log_likelihood = {state: 0.0 for state in states}
    for step, signal in enumerate(observed):
        matching = [
            row for row in rows
            if row.channel == signal.channel and row.prefix == tuple(observed[:step])
        ]
        if len(matching) != 1:
            raise ValueError(f"unmodeled or ambiguous history at step {step}")
        row = matching[0]
        if signal.outcome not in row.outcomes:
            raise ValueError(f"unknown outcome at step {step}")
        for state in states:
            probability = row.outcomes[signal.outcome][state]
            increment = float("-inf") if probability == 0.0 else log(probability)
            if log_likelihood[state] == float("-inf") or increment == float("-inf"):
                log_likelihood[state] = float("-inf")
            else:
                log_likelihood[state] += increment
        if not any(value != float("-inf") for value in log_likelihood.values()):
            raise ValueError(f"zero-likelihood sequence at step {step}")

    log_weights = {
        state: (log(prior[state]) if prior[state] > 0.0 else float("-inf"))
               + log_likelihood[state]
        for state in states
    }
    maximum = max(log_weights.values())
    if maximum == float("-inf"):
        raise ValueError("zero posterior mass")
    normalizer = sum(
        exp(value - maximum) for value in log_weights.values()
        if value != float("-inf")
    )
    posterior_by_state = {
        state: (exp(value - maximum) / normalizer if value != float("-inf") else 0.0)
        for state, value in log_weights.items()
    }
    return posterior_by_state, log_likelihood


def exact_identifiability_fixture(drift_probability: float = 0.2) -> tuple[float, float]:
    """TV between no-drift/drift observation laws, with and without a fresh anchor."""
    prior = {0: 0.5, 1: 0.5}
    report_accuracy = 0.9
    anchor_accuracy = 0.9
    report_h0 = {r: 0.0 for r in (0, 1)}
    report_h1 = {r: 0.0 for r in (0, 1)}
    joint_h0 = {(r, c): 0.0 for r, c in product((0, 1), repeat=2)}
    joint_h1 = {(r, c): 0.0 for r, c in product((0, 1), repeat=2)}

    for old_state, report in product((0, 1), repeat=2):
        p_report = report_accuracy if report == old_state else 1.0 - report_accuracy
        base = prior[old_state] * p_report
        report_h0[report] += base
        report_h1[report] += base  # later state drift cannot change an earlier report
        for anchor in (0, 1):
            p_anchor_h0 = anchor_accuracy if anchor == old_state else 1.0 - anchor_accuracy
            joint_h0[(report, anchor)] += base * p_anchor_h0
            p_anchor_h1 = 0.0
            for current_state in (0, 1):
                p_current = (
                    1.0 - drift_probability if current_state == old_state
                    else drift_probability
                )
                p_anchor = (
                    anchor_accuracy if anchor == current_state
                    else 1.0 - anchor_accuracy
                )
                p_anchor_h1 += p_current * p_anchor
            joint_h1[(report, anchor)] += base * p_anchor_h1

    tv_report_only = 0.5 * sum(
        abs(report_h0[r] - report_h1[r]) for r in (0, 1)
    )
    tv_with_anchor = 0.5 * sum(
        abs(joint_h0[key] - joint_h1[key]) for key in joint_h0
    )
    return tv_report_only, tv_with_anchor


def run() -> dict:
    prior = {"A": 0.5, "B": 0.5}
    first = Signal("source", "positive")
    copied_rows = [
        Row("source", (), {
            "positive": {"A": 0.9, "B": 0.1},
            "negative": {"A": 0.1, "B": 0.9},
        }),
        Row("mirror", (first,), {
            "positive": {"A": 1.0, "B": 1.0},
            "negative": {"A": 0.0, "B": 0.0},
        }),
    ]
    copied_posterior, log_likelihood = posterior(
        prior, [first, Signal("mirror", "positive")], copied_rows
    )
    naive_independence_a = 0.9**2 / (0.9**2 + 0.1**2)
    assert abs(copied_posterior["A"] - 0.9) < 1e-12
    assert abs(copied_posterior["B"] - 0.1) < 1e-12

    fresh_first = Signal("passive", "ambiguous")
    fresh_rows = [
        Row("passive", (), {"ambiguous": {"A": 1.0, "B": 1.0}}),
        Row("fresh_probe", (fresh_first,), {
            "supports_A": {"A": 0.9, "B": 0.1},
            "supports_B": {"A": 0.1, "B": 0.9},
        }),
    ]
    fresh_posterior, _ = posterior(
        prior,
        [fresh_first, Signal("fresh_probe", "supports_A")],
        fresh_rows,
    )
    assert abs(fresh_posterior["A"] - 0.9) < 1e-12

    tv_report_only, tv_with_anchor = exact_identifiability_fixture()
    assert tv_report_only < 1e-15
    assert abs(tv_with_anchor - 0.128) < 1e-12

    return {
        "fixture": "history-conditional-copy-and-fresh-anchor-v1",
        "posterior_after_copied_report": copied_posterior,
        "naive_independence_posterior_A": naive_independence_a,
        "log_likelihood_by_state": log_likelihood,
        "posterior_after_fresh_probe": fresh_posterior,
        "historical_report_only_tv": tv_report_only,
        "with_fresh_anchor_tv": tv_with_anchor,
        "identifiability_parameters": {
            "state_prior": [0.5, 0.5],
            "historical_report_accuracy": 0.9,
            "fresh_anchor_accuracy": 0.9,
            "post_capture_flip_probability_under_drift": 0.2,
        },
        "claim_boundary": (
            "Exact finite synthetic fixture only; no live-data calibration, "
            "causal identification, or external SOTA comparison."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=2, sort_keys=True))
