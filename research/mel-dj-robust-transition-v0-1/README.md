# MEL-DJ-012 robust transition evaluator prototype

This standalone research crate contains the first pure-Rust decision kernel for MEL-DJ-012.

## Scope

- Evaluates a candidate against an explicit finite set of jointly admissible scenarios.
- Requires a non-empty admission-receipt reference and an explicit scenario-set status; incomplete/rejected sets cannot yield a qualified result.
- Keeps hard feasibility separate from required-claim support and soft outcome envelopes.
- Emits RobustlyQualified, ConditionallyQualified, EvidenceAcquisitionRecommended, or Abstained.
- Recommends evidence acquisition only for a calibrated, in-domain, receipt-bound action with positive net decision value and all hard resource budgets feasible; an incomplete scenario set additionally requires the action to declare that it addresses the coverage gap.
- Sorts scenario, hypothesis and reason outputs so equivalent input permutations produce the same structural receipt.
- Deserializes and replays the checked-in eleven-case JSON oracle in Rust tests with unknown-field rejection.
- Binds each decision receipt to its joint-scenario admission reference and any recommended measurement's evidence receipt reference.
- Uses integer outcome units; it does not make floating-point probability or calibration claims.

## Test inventory

The prototype currently contains 21 authored Rust unit tests. These test cases are source code, not execution results; exact-head Rust 1.96 CI must complete before any pass is claimed.

## Non-goals

This is not integrated into Muse's protocol crate, not an audio processor, not a transition renderer, not a beat tracker, and not a live runtime. It checks that scenario-set and measurement evidence-receipt IDs are present and carries them in the decision receipt, but does not authenticate them or independently prove scenario-set completeness. It does not compute EVSI or verify likelihood calibration itself. Those claims must arrive through qualified evidence from MEL-HEAR-020 / #14373 and receipt/resource owners #14370 / #14385.

The structs are currently adapter-local research types. Before production integration, map them to the canonical source, reference-envelope, likelihood and resource contracts rather than copying those schemas.

## Run

From this directory:

    cargo fmt --all -- --check
    cargo test --locked --all-targets
    cargo clippy --locked --all-targets -- -D warnings

The authoring environment used for this repository update did not contain Rust tooling, so no compile, test, or Clippy pass is claimed.
