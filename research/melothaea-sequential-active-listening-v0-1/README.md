# MEL-HEAR-018 sequential active listening planner and runtime v0.1

Standalone finite-horizon planner plus a receipt-bound execution state machine for adaptive auditory analysis.

## Qualification commands (Rust 1.96.0)

    cargo fmt --all -- --check
    cargo test --locked --all-targets
    cargo clippy --locked --all-targets -- -D warnings
    cargo run --locked -- ../../benchmarks/mel/fixtures/mel-hear-018-xor-complementary-probes-v0-1.json

The planner XOR fixture is a synthetic known-answer counterexample to myopic one-step EVSI. One-step policy stops at risk 0.5; the two-step planner should select both complementary probes and reach expected risk zero at total cost two.

The runtime replay fixture is exercised by the Rust test `runtime::tests::xor_runtime_replays_actual_receipts_and_replans`. It starts a session, accepts the first actual outcome, recomputes the next policy from the observed posterior and measured cost, accepts the second receipt, and reaches the known XOR decision. The fixture uses synthetic digest tokens; it contains no audio and is not an auditory-performance result.

## Runtime contract

- Recompute and verify the current plan before accepting a receipt.
- Accept only the action selected by that plan and the exact current step index.
- Bind session/task/source, sample clock, exact half-open sample support, action implementation/configuration, likelihood-model digest, cost-profile digest, measured output digest and upstream evidence-receipt digest.
- Apply the observed likelihood exactly once; duplicate receipts and repeated actions are rejected.
- Replan from the posterior and measured cost, not the planner's hypothetical branches.
- Retain and terminate on observations assigned zero probability by the supplied model; never silently renormalize them.
- Retain a real budget overrun and stop further execution instead of hiding it behind the forecast cost.

The host must recompute materialized-byte digests and the upstream source/support evidence before constructing a receipt. The runtime checks digest format and binding equality; it does not read or hash PCM itself. Production persistence must be monotonic / append-only to prevent rollback to an earlier session snapshot. The runtime is not a signature authority or secure storage implementation.

## Claim boundary

The planner is optimal only for its supplied finite problem and bounded horizon. The runtime validates receipt linkage and state transitions, not that an analysis algorithm actually measured the intended musical property, that a likelihood model is calibrated, that the hypothesis set is complete, or that the resulting musical claim is perceptually true. Real-audio and human-listener qualification remain separate.
