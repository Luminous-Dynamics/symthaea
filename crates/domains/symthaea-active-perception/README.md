# symthaea-active-perception

Deterministic policy baseline for choosing the next observation in Symthaea.

## Scope

This crate ranks **one next observation** using predicted decision-relevant information gain per normalized resource cost. It can choose among screenshot refreshes, screen crops, AT-SPI reads, OCR, VLM calls, structured application-state reads, and terminal output.

Consent and scope are hard gates supplied by the permission-owning adapter. The policy cannot grant permissions, start capture, inject input, or execute actions.

## Policy

Candidates are rejected when unavailable, not consented, out of scope, below the minimum expected information gain, or above any hard budget. Remaining candidates are ranked deterministically by:

    expected_information_gain_bits / weighted_normalized_cost

Ties use candidate ID. Only one observation is selected per cycle; after the observation is ingested, the caller updates its belief and recomputes the candidates. A missing selection means stop/abstain for the cycle.

This is a transparent greedy baseline, not a globally optimal multi-dimensional knapsack solver. Expected gain is a prediction; realized information gain must be computed by the independent evaluator using held-out ground truth.

## Run

    nix develop
    cargo test -p symthaea-active-perception
    cargo clippy -p symthaea-active-perception --all-targets -- -D warnings
    cargo fmt --check

## Research design

See `docs/ACTIVE_PERCEPTION_POLICY_V0_1.md` for the paradigm, competing baselines, ablations, and LEDB evaluation protocol.

## Safety

- No capture or input API is present.
- No permission can be granted by this crate.
- The policy only considers candidates already marked available, consent-valid and scope-authorized.
- Resource limits are hard constraints, not soft penalties.
