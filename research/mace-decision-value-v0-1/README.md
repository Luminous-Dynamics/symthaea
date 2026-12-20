MACE counterfactual decision-value evaluator

This standalone Rust crate contains two separate evaluators:

1. Six-arm matched decision-value analysis for random acquisition, fixed BM25, hybrid RRF, strategy memory, EVSI and strategy-memory plus EVSI.
2. Paired counterfactual decision-critical memory analysis with L1 historical-fact recovery and L2 next-action selection across A/B trajectory pairs.

The detailed protocol and benchmark crosswalk are in docs/research/MACE_COUNTERFACTUAL_DECISION_VALUE_V0_1.md.

Diagnostic-only: the crate does not run agents/retrievers, authenticate oracle custody, prove source truth or authorize actions.

Local commands: cargo test --manifest-path research/mace-decision-value-v0-1/Cargo.toml and cargo clippy --manifest-path research/mace-decision-value-v0-1/Cargo.toml --all-targets -- -D warnings.
