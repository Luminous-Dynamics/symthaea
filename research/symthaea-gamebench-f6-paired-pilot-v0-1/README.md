# GameBench F6 Paired Intervention Pilot v0.1

**Status:** executable deterministic pilot harness; exact-head qualification pending.  
**Date:** 2026-12-20  
**Owner:** #14655  
**Dependency stack:** #14138 → #14259 → #14647

## Purpose

This pilot exercises the actual GameBench F6 hidden-mechanics environment and the typed receipt adapter over matched worlds with identical initial observations and different hidden switch rules. It measures experiment choice, terminal success, intervention cost, and forecast calibration separately.

This is not a population treatment-effect experiment. We deliberately do not pass F6 through the statistical power/alpha/MDE validator in PR #14648: F6 is a deterministic finite-world mechanism-identification task, not a powered sample-based estimand.

## Candidate arms

- **no-probe-north** and **no-probe-east**: route commitments without an intervention.
- **seeded-random-probe**: reproducible candidate-owned 50% probe schedule on the frozen seed set.
- **entropy-greedy**: selects the binary switch experiment using a one-bit outcome-entropy threshold.
- **decision-sensitive**: probes only when the candidate-visible hypothesis consequences have no common optimal first action.
- **overconfident-north**: executes the same successful intervention but submits a deliberately biased forecast as a calibration negative control.

Candidate policy selection receives no SwitchEffect, hidden world label, evaluator RNG state, exact route, or evaluator loss. The runner owns hidden-rule selection, opaque episode/invocation IDs, actual F6 evidence events, and receipt validation. Candidate forecast probabilities are recorded before the environment action; the adapter consumes the actual step_with_evidence result.

## Frozen pilot design

- Candidate RNG seeds: 0 through 15 (16 seeds).
- Hidden worlds: OpenNorthGate and OpenEastGate, paired on every candidate seed.
- Total: 16 × 2 × 6 = **192 episodes**.
- Initial observation digest must match within every pair.
- Each accepted switch event uses the shared F6 adapter and actual runner invocation ID.
- No-probe and random failures remain in all denominators.
- The CSV example prints evaluator-side hidden-rule labels separately from candidate policy output.

## Metrics

The harness reports terminal success, intervention rate, accepted-receipt rate conditional on intervention, actual intervention cost, actions used, and forecast multiclass Brier score. Brier scores average over intervention episodes only; missing forecasts are not imputed as zero. A calibrated uniform forecast over the two equally represented outcomes scores 0.5. The overconfident negative control is expected to succeed while scoring approximately 0.9802 mean Brier, illustrating that task success is not forecast calibration.

## Run

Install Rust 1.96.0 with rustfmt and clippy:

```bash
cargo fmt --manifest-path research/symthaea-gamebench-f6-paired-pilot-v0-1/Cargo.toml -- --check
cargo test --manifest-path research/symthaea-gamebench-f6-paired-pilot-v0-1/Cargo.toml --locked --all-targets
cargo clippy --manifest-path research/symthaea-gamebench-f6-paired-pilot-v0-1/Cargo.toml --locked --all-targets -- -D warnings
cargo run --manifest-path research/symthaea-gamebench-f6-paired-pilot-v0-1/Cargo.toml --locked --example paired_f6_pilot
```

The exact-head workflow runs all four commands. The CSV stream goes to stdout; aggregate rows go to stderr.

## Claim ceiling

This is a small deterministic smoke/pilot cohort, not a powered confirmatory experiment and not SOTA. The two hidden-rule variants are intentionally narrow; no broad family or semantic transfer is established. The in-memory runner is a test harness, not independent process isolation or durable append-only event attestation. The trusted runner must still bind forecasts to its external event log in any confirmatory campaign.
