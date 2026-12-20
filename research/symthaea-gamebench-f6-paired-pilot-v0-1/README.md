# GameBench F6 Paired Intervention Pilot v0.1

**Status:** executable deterministic pilot harness; final snapshot at `f5e34245ac096e861a23f8fb09e72753ae940045` passed exact-head Rust 1.96 formatting, 14 tests, strict Clippy and 192-episode execution.  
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
- `f6_navigation_observation` projects the public 3×2 F6 layout into the existing complete-map navigation observation: closed gates become walls, open gates become floor, and the goal/position/action budget remain explicit. It is designed for reuse by the existing FEP, spatial-HDC and HDC-LTC navigation candidates.
- No-probe and random failures remain in all denominators.
- The CSV example prints evaluator-side hidden-rule labels separately from candidate policy output.
- Exact execution artifacts are committed under `results/`: 192 episode rows, six aggregate rows, and a JSON run manifest containing the source commit, run/job IDs, toolchain, seeds, arms and claim limitations.

## Metrics

The harness reports terminal success, intervention rate, accepted-receipt rate conditional on intervention, actual intervention cost, actions used, and forecast multiclass Brier score. Brier scores average over intervention episodes only; missing forecasts are not imputed as zero. A calibrated uniform forecast over the two equally represented outcomes scored 0.5. The overconfident negative control succeeded on all 32 episodes while scoring 0.9802 mean Brier, illustrating that task success is not forecast calibration.

## Run

Install Rust 1.96.0 with rustfmt and clippy:

```bash
cargo fmt --manifest-path research/symthaea-gamebench-f6-paired-pilot-v0-1/Cargo.toml -- --check
cargo test --manifest-path research/symthaea-gamebench-f6-paired-pilot-v0-1/Cargo.toml --locked --all-targets
cargo clippy --manifest-path research/symthaea-gamebench-f6-paired-pilot-v0-1/Cargo.toml --locked --all-targets -- -D warnings
cargo run --manifest-path research/symthaea-gamebench-f6-paired-pilot-v0-1/Cargo.toml --locked --example paired_f6_pilot
```

The exact-head workflow runs all four commands. The CSV stream goes to stdout; aggregate rows go to stderr.

## Exact-head execution receipt

The pilot data was first produced by run [50657272193](https://github.com/Luminous-Dynamics/symthaea/actions/runs/50657272193), job `156311900967`, from code commit `5dcd4462dacd3ad52930b1d2d362a2f662b48bbe`. The final snapshot including the archived CSVs, manifest and README passed again in [run 50657613803](https://github.com/Luminous-Dynamics/symthaea/actions/runs/50657613803), on commit `4149fb9a159c567efaeaadb4520e7542b16b6152`.

Both runs completed:
- Rust 1.96.0 formatting;
- **14 tests passed, 0 failed** on the final projection-enabled snapshot;
- strict Clippy with `-D warnings`;
- the actual `paired_f6_pilot` executable.

Measured aggregates (32 episodes per arm):

| Arm | Successes | Interventions | Accepted receipts | Mean actions | Mean Brier |
|---|---:|---:|---:|---:|---:|
| no-probe-north | 0/32 | 0 | 0 | 8.0 | — |
| no-probe-east | 0/32 | 0 | 0 | 8.0 | — |
| seeded-random-probe | 16/32 | 16 | 16 | 5.5 | 0.5000 |
| entropy-greedy | 32/32 | 32 | 32 | 3.0 | 0.5000 |
| decision-sensitive | 32/32 | 32 | 32 | 3.0 | 0.5000 |
| overconfident-north | 32/32 | 32 | 32 | 3.0 | 0.9802 |

The output files in `results/` preserve raw per-episode records, aggregates and provenance. This run used fixed candidate seeds 0–15 and both hidden F6 rules, for 192 episodes total.

## Reusing the existing Symthaea navigation adapters

The F6 projection maps the public 3×2 layout into the GameBench `Observation` contract without consulting the hidden rule. This enables the next ablation to reuse the existing `FepNavigationCandidate`, `HdcSpatialCandidate` and `HdcLtcSpatialCandidate` through their `InteractiveCandidate<Observation, Action>` interface. The integration is tracked in [issue #14661](https://github.com/Luminous-Dynamics/symthaea/issues/14661); those component arms are **not yet included** in the six-arm metrics above.

## Claim ceiling

This is a small deterministic smoke/pilot cohort, not a powered confirmatory experiment and not SOTA. The two hidden-rule variants are intentionally narrow; no broad family or semantic transfer is established. The in-memory runner is a test harness, not independent process isolation or durable append-only event attestation. The trusted runner must still bind forecasts to its external event log in any confirmatory campaign.
