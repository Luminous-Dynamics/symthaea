# MEL-HEAR-021 — Vector resource frontier evaluator v0.1

A standard-library Rust reference evaluator for finite active-listening policy
candidates. It scores expected terminal decision risk separately from
worst-case resource consumption, enforces each hard resource limit on every
terminal path, and computes the exact non-dominated frontier over the supplied
finite candidate set.

## Resource semantics

The resource vector is wall time (ms), CPU time (ms), peak host memory (bytes),
peak GPU memory (bytes), energy (mJ), and human review (ms).

A measured value is a non-negative integer. None / JSON null means not measured
or unsupported, never zero. In hard_limits, null means no hard limit for that
dimension. In an attempt resource_use object, null means telemetry is unknown.
Missing measurement on a constrained dimension makes feasibility unknown.
Missing measurement on a selected Pareto dimension prevents frontier admission.

A failed, cancelled, partial or rejected attempt still consumes resources. Every recorded attempt is charged; unknown cost is never replaced with zero.

The v0.1 policy paths are sequential attempt histories. Wall time, CPU time, energy and human-review time accumulate by checked sum. Peak host/GPU memory accumulates by maximum across attempts, not by sum. Concurrent attempts need a separately measured composite path profile; they must not be represented as sequential histories.

## Evaluation model

The upstream planner supplies a bounded list of terminal paths for each
candidate policy. Each path provides its probability, terminal Bayes risk,
and all attempt receipts that occurred on that path. Probabilities must be
finite, strictly positive and sum to one. Zero-probability outcomes are
omitted from the possible-path set. If the caller cannot certify that the
terminal path enumeration is complete, feasibility and expected terminal
risk are both reported as unknown; a normalized partial subset is not treated
as an exhaustive risk estimate.

The evaluator computes expected terminal risk, worst-case resource use in each
dimension, per-path hard-limit feasibility, and exact Pareto dominance over
expected risk plus the selected resource dimensions.

A known hard-limit breach makes the candidate infeasible. Missing telemetry
on a constrained dimension or incomplete path enumeration makes feasibility
unknown unless a known breach already proves infeasibility. Only feasible
candidates with complete measurements on all selected Pareto dimensions enter
the frontier. Tied candidates are all preserved. No weighted sum, hidden
scalarization, or single winner is produced.

## Boundedness and trust boundary

Caps are 256 policies, 4,096 paths per policy, 65,536 total paths, and 256
attempts per path. Resource accumulation uses checked integer addition and
rejects overflow.

Receipt digests are checked for lowercase SHA-256 syntax only. This crate does
not authenticate receipts, prove path enumeration exhaustive, estimate
outcome likelihoods, generate policy trees, execute measurements, or
authorize actions. It evaluates the exact finite policy/path inputs supplied
by its caller. Production use must obtain resource receipts from an
independently trusted measurement/authority boundary and reconcile retries,
cancellations, partial results and failures in an append-only attempt ledger.

This is a reference evaluator for issue #14385 / MEL-HEAR-021. It does not
replace the scalar finite-horizon planner or one-step EVSI engine.
