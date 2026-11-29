# MEL-HEAR-022 property-effect evaluator v0.1

Standalone Rust evaluator for whether an independently measured, materialized acoustic intervention supports its declared target musical-property effect.

## Qualification commands (Rust 1.96.0)

    cargo fmt --all -- --check
    cargo test --locked --all-targets
    cargo clippy --locked --all-targets -- -D warnings
    cargo run --locked -- ../../benchmarks/mel/fixtures/mel-hear-022-pulse-rate-stay-v0-1.json

The committed fixture is synthetic: source pulse rate 120.00 BPM, output 120.02 BPM, paired delta 0.02 BPM, preregistered 90% interval [-0.02, 0.06] BPM and ±0.10 BPM equivalence margin. The full interval lies inside the margin, so the evaluator returns Supported. The confidence level and primary-analysis selection protocol are themselves frozen before acquisition. This proves only the deterministic rule on the fixture; it is not an audio measurement or claim about a real recording.

## Decision rules

For paired property change Δ and a preregistered smallest effect size of interest m:

- **Invariant:** Supported only when the full confidence interval is contained in [-m, +m].
- **Non-invariant:** Supported only when the full interval is strictly above +m or strictly below -m.
- **Equivariant:** Supported only when the full interval of observed Δ lies within the preregistered expected property-map effect Δ* ± τ.
- **Ambiguous:** the interval crosses a decision boundary.
- **NotEstimable:** underpowered, out-of-domain, explicitly not estimable, or not covered by the declared measurement evidence.
- **Invalid:** the upstream measurement marks the evidence invalid. Structural, provenance, lineage, unit and preregistration mismatches are rejected as errors.

A failure to reject a conventional difference test is not accepted as evidence of equivalence. The confidence level, margin/tolerance, authority, and analysis-selection protocol are bound before acquisition. A non-primary, post-hoc selected measurement method is rejected for the primary disposition.

## Required upstream authorities

- MEL-HEAR-012 validates the intervention manifest and exact materialized input/output artifact bindings.
- The audio evidence-window authority verifies exact source and output sample windows.
- The measurement authority supplies a paired interval, method/calibration identities and dependence design (including clustering by source-work and performer/session).
- A task-specific preregistration authority supplies the SESOI/equivariance tolerance and confidence level before output measurement.
- A musician/reference authority supplies task-specific perceptual calibration where a human claim is made.

This crate checks the supplied binding and statistical summary. It does not decode PCM, rerun the estimator, calculate confidence intervals, authenticate panel membership or verify signatures. A digest establishes byte identity, not evidence validity.

## Deliberate limits

V0.1 evaluates one scalar property per case, with one paired confidence interval. It does not conflate properties into a universal similarity score. Categorical/vector properties, simultaneous multi-property familywise control, hierarchical bootstrap calculation and sequentially adjusted inference are later work. Until those are implemented, callers must preregister a primary property/method and report all secondary analyses separately.

## Claim boundary

Supported means only that the supplied confidence interval satisfies the preregistered rule for this bound property, materialized source/output, sample windows and measurement domain. It does not imply universal musical identity, aesthetic quality, intent, cultural validity or generalization outside the validated domain.
