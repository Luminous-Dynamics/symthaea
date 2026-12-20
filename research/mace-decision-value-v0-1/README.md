MACE counterfactual decision-value evaluator

Standalone Rust analysis crate with two distinct estimators:

1. Six-arm matched decision-value analysis for random acquisition, fixed BM25, hybrid RRF, strategy memory, EVSI and strategy-memory plus EVSI.
2. Paired counterfactual memory analysis with historical-fact L1 and next-action L2 across A/B trajectory pairs.

Both use the same inferential hierarchy: task family → content-addressed independent task root → nested seed/pair observations. Point estimates weight families equally and average roots within family; confidence intervals use a two-stage family-then-root bootstrap (2,000 replicates). Confirmatory reporting requires at least 96 unique task-root digests, 16 independent task families, at least six roots in every family and five seeds; smaller or family-imbalanced samples are diagnostic only.

Protocol and benchmark crosswalk: `docs/research/MACE_COUNTERFACTUAL_DECISION_VALUE_V0_1.md`.

Diagnostic-only: the crate does not run agents/retrievers, authenticate oracle custody, prove source truth, or authorize actions. Synthetic fixtures test evaluator behavior only.

Commands:

```bash
cargo fmt --manifest-path research/mace-decision-value-v0-1/Cargo.toml -- --check
cargo test --locked --manifest-path research/mace-decision-value-v0-1/Cargo.toml
cargo clippy --locked --manifest-path research/mace-decision-value-v0-1/Cargo.toml --all-targets -- -D warnings
```
