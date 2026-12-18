# MEL-HEAR-021 — Multi-resource feasibility and Pareto frontier v0.1

## Objective

Provide an executable reference evaluator for multi-resource active-listening
policies. The evaluator must not exchange a hard wall-time, CPU, host-memory,
GPU-memory, energy, or human-review limit for a reduction in expected decision
risk.

This is the first evaluator tranche for issue #14385. It consumes finite
candidate policy paths from an upstream planner; it does not implement a
second likelihood learner or action dispatcher.

## Mathematical contract

For candidate policy pi, terminal paths omega, path probability p_omega,
terminal Bayes risk R_omega, and path resource vector c_omega:

    E[R | pi] = sum_omega p_omega * R_omega

For every resource dimension j, worst-case resource use is:

    Cmax_j(pi) = max_omega c_omega,j

The candidate is feasible only if every declared hard limit is satisfied on every enumerated path and the path set is complete. If a constrained resource is unmeasured, feasibility is unknown; a known breach establishes infeasibility. Failed, cancelled, rejected and partial attempts remain charged to the path on which they occurred. If path completeness is not certified, expected terminal risk is also reported as unknown: normalization of a partial subset does not establish an exhaustive risk estimate.

For v0.1, each terminal path is a sequential attempt history: wall time, CPU time, energy and human-review time are accumulated by checked sum; peak host/GPU memory is the maximum across attempts. Concurrent attempts require an independently measured composite path profile and are not represented by this sequential adapter.

The Pareto objective is:

    (E[R], Cmax_j1, ..., Cmax_jk)

with every component minimized. A candidate is admitted only if it is
feasible and every selected resource objective is measured. Strictly
dominated candidates are removed; exact ties are preserved. This is an exact
frontier only over the caller-supplied bounded candidate universe.

## Deliverables in v0.1

- typed six-dimensional resource vectors with explicit unknown telemetry;
- complete-path probability and risk validation;
- independent per-path hard-limit checks;
- failed, partial, rejected and cancelled attempt cost accounting;
- overflow-safe resource aggregation;
- deterministic Pareto filtering with tie preservation;
- JSON Schema and synthetic known-answer fixture;
- standard-library Rust tests and pinned Rust 1.96.0 workflow.

## Known-answer fixture

The fixture defines three policies:

- low-risk-high-gpu-memory has expected risk 0.14 but exceeds the 2,048-byte
  GPU-memory cap at 4,096 bytes, so it is infeasible regardless of its risk
  advantage;
- balanced has expected risk 0.19 and remains feasible;
- lean has expected risk 0.30 and lower wall-time, CPU, memory and review
  consumption.

Balanced and lean are both retained on the Pareto frontier. Energy is
explicitly unmeasured and unconstrained; its report remains unknown rather
than becoming zero.

## Prospective qualification gates

These are requirements, not measured outcomes:

- 100% exact frontier recovery on bounded deterministic reference fixtures;
- zero candidates marked feasible after any known hard-limit breach;
- zero candidates marked feasible when constrained telemetry is missing;
- zero missing resource values converted to zero;
- 100% charging of failed, cancelled, rejected and partial attempts when
  receipts record consumption;
- exact deterministic output under candidate and path input permutations;
- zero integer-overflow acceptance;
- no scalarized recommendation labelled vector-feasible without independent
  dimension checks.

## Comparator design

Compare against always-run-all, fixed schedules, entropy reduction per
weighted scalar cost, one-step EVSI/cost, the finite-horizon scalar-budget
planner, and an exact bounded vector-budget oracle. Use identical priors,
losses, action catalogues and receipt sets. Record risk, coverage, wall-time,
CPU, host/GPU memory, measured energy, human review, and hard-budget
violations separately. Report p50/p95/p99/worst-case resource use only where
the measurement source is available. Missing telemetry is a coverage gap,
not zero consumption.

## Claim boundary

The evaluator validates supplied resource and path records. It does not prove
that a receipt is authentic, that enumerated paths cover every possible
outcome, that likelihoods are calibrated, or that the musical decision is
correct. Those claims remain with the receipt authority, path generator,
calibration programme and independent audio evaluation.
