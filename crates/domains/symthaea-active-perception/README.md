# symthaea-active-perception

Deterministic policy baseline for choosing the next observation in Symthaea.

## Scope

This crate ranks **one next observation** using either predicted information gain or predicted reduction in normalized decision loss, per weighted normalized resource cost. It can choose among screenshot refreshes, screen crops, AT-SPI reads, OCR, VLM calls, structured application-state reads, and terminal output.

The two objectives answer different questions:

- **Information gain:** which observation is expected to reduce uncertainty most?
- **Decision-loss reduction:** which observation is expected to improve the pending decision most?

The second objective can prefer an observation with less entropy reduction when it is materially more useful for the decision. Its estimate is still a policy prediction; the independent evaluator must score the realized task outcome and decision loss.

Consent and scope are hard gates supplied by the permission-owning adapter. The policy cannot grant permissions, start capture, inject input, or execute actions.

## Policy

Candidates are rejected when unavailable, not consented, out of scope, below the selected objective's minimum value, or above any hard budget. Remaining candidates are ranked deterministically by:

    selected_objective_value / weighted_normalized_cost

When the objective is InformationGain, selected_objective_value is measured in predicted bits. When the objective is DecisionLossReduction, it is a predicted normalized reduction in expected decision loss in [0, 1].

The report also returns the feasible Pareto frontier across selected-objective value, latency, bytes, model calls and privacy exposure. Dominated candidates are removed; genuine trade-offs remain visible. Exact metric ties use candidate ID for deterministic de-duplication. The scalar weighted policy still selects one observation per cycle; after ingesting it, the caller updates its belief and recomputes candidates. A missing selection means stop/abstain for the cycle.

This is a transparent greedy baseline, not a globally optimal multi-dimensional knapsack solver. Expected gain is a prediction; realized information gain must be computed by the independent evaluator using held-out ground truth.

## Run

    nix develop
    cargo test -p symthaea-active-perception
    cargo clippy -p symthaea-active-perception --all-targets -- -D warnings
    cargo fmt --check

The crate currently includes **17 authored Rust unit tests** covering objective selection, hard permissions/budgets, abstention, tie-breaking, and Pareto dominance/trade-offs. They have not been executed in this authoring environment.

## Research design

See `docs/ACTIVE_PERCEPTION_POLICY_V0_1.md` for the paradigm, competing baselines, ablations, and LEDB evaluation protocol.

## Safety

- No capture or input API is present.
- No permission can be granted by this crate.
- The policy only considers candidates already marked available, consent-valid and scope-authorized.
- Resource limits are hard constraints, not soft penalties.
- Decision-loss reduction is a planner prediction, never an authority grant or an evaluator score.
