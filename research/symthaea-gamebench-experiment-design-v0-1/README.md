# GameBench Experiment Design & Model Adequacy v0.1

**Status:** executable research prototype; exact-head Rust 1.96.0 formatting, 41 tests, and strict Clippy passed on `4ca84c0fa079b5deda89469c3c08a1baf7aea020`.  
**Date:** 2026-12-20  
**Protocol:** `docs/research/SYMTHAEA_GAMEBENCH_EXPERIMENT_DESIGN_AND_MODEL_ADEQUACY_V0_1_2026-12-20.md`  
**Owner:** #14648 / draft PR #14648  
**Dependencies:** transition receipt API in `research/symthaea-gamebench-transition-bridge-v0-1/`

## Purpose

This crate validates the *pre-registration contract* for a candidate-designed causal experiment before the trusted runner permits execution. It enumerates the 42-template development matrix (7 causal families × 2 task roles × 3 regimes), checks design permissions and declared assumptions, checks power/sample/resource thresholds supplied by the evaluator-owned public task contract, and verifies the outcome forecast's binding to the current episode, invocation, design, action and observation.

It reuses `InterventionForecast` and `canonical_forecast_sha256` from the transition-evidence bridge. It does not implement another posterior, EVSI estimator, active-design optimizer, policy oracle, hash scheme, or run ledger.

## What the validator guarantees

- The estimand matches the public task contract.
- Intervention target, action, treatment, control, assignment method and measurement channels are authorized.
- Treatment and control differ; identifiers and measurement channels are not duplicated.
- Forecast episode, invocation, design, action, and pre-observation match the current runner contract.
- Forecast emission time and sequence precede the next expected intervention event.
- Forecast probabilities are finite, normalized, non-duplicated, and cover exactly the public outcome vocabulary.
- Sample size matches the resource request; all resource dimensions stay within their separate ceilings.
- Alpha, target power and minimum detectable effect are checked against the frozen sample-size plan; stricter or changed targets are reported Underpowered rather than borrowing a weaker design's sample size.
- Missing declared exchangeability / selection-bias assumptions are reported as `Confounded`; other missing required assumptions are `NonIdentifiable`.
- Underpowered designs are distinguished from invalid designs; out-of-family tasks remain `OodUnresolved`.
- Independent evaluator diagnostics aggregate assumption support, violations and inconclusive checks into `Supported`, `Confounded`, `ModelMisfit`, `NonIdentifiable`, `Underpowered` or `OodUnresolved`.
- Material-effect disposition uses the confidence interval and a preregistered equivalence margin: `NoMaterialEffect` is returned only when the entire interval is strictly inside `[-delta, +delta]` and the sample-size contract is met.

## Statistical boundary

This crate does **not** derive sample size or statistical power from raw data. `TaskContract.required_sample_size`, `required_power`, `required_alpha`, and `minimum_material_effect` must be supplied by the trusted evaluator from a preregistered operating-characteristic / power analysis for that task, estimand, assignment method and assumptions. Do not use the validator's `Ready` status as proof that the declared assumptions are true or the real-world model is adequate.

The validator checks the pre-registration envelope. `TaskContract.required_diagnostic_sample_size` is supplied by the evaluator for the frozen adequacy checks. After data acquisition, an independent statistical evaluator must produce the assumption diagnostics and confidence intervals; this crate only aggregates those evaluator outputs and does not generate diagnostics or infer power from raw data. The independent evaluator must assess the estimand, assumptions, type-I error, power, multiplicity, model fit and terminal decision. A non-significant result is not `NoMaterialEffect`; that disposition requires adequate sample size and the entire confidence interval strictly inside the preregistered equivalence band.

A candidate-supplied emission sequence is not cryptographic proof of pre-registration. The trusted runner must bind it to its append-only event log. The transition bridge revalidates forecast/event binding during actual state-changing execution.

## Run

Install Rust 1.96.0 with `rustfmt` and `clippy`, then execute:

```bash
cargo fmt --manifest-path research/symthaea-gamebench-experiment-design-v0-1/Cargo.toml -- --check
cargo test --manifest-path research/symthaea-gamebench-experiment-design-v0-1/Cargo.toml --locked --all-targets
cargo clippy --manifest-path research/symthaea-gamebench-experiment-design-v0-1/Cargo.toml --locked --all-targets -- -D warnings
```

## Authored tests and claim ceiling

The current source contains **41 Rust tests**, all passed on exact head `4ca84c0fa079b5deda89469c3c08a1baf7aea020`. Duplicate exact-head runs [50643766178](https://github.com/Luminous-Dynamics/symthaea/actions/runs/50643766178) and [50643762022](https://github.com/Luminous-Dynamics/symthaea/actions/runs/50643762022) completed Rust 1.96 formatting, all 41 tests, and strict Clippy with `-D warnings`. Tests include:
- exact 42-template coverage and uniqueness;
- ready / underpowered / confounded / non-identifiable / out-of-family classifications;
- estimand, intervention target, action, treatment, control, assignment and measurement authorization;
- resource ceilings, sample/resource consistency, alpha/power/MDE validity;
- forecast binding, timing, exact outcome vocabulary, probability normalization and duplicate rejection;
- malformed contract and duplicate assumption controls;
- evaluator-side assumption diagnostics, confounding/model-misfit/OOD/inconclusive/underpowered classification;
- confidence-interval equivalence and material-effect disposition, including controls against false `NoMaterialEffect` claims.

These tests qualify only this schema/validator implementation, not the statistical correctness or independence of the evaluator-supplied inputs. They do not establish candidate competence or performance. It would not establish candidate competence, experimental-design superiority, statistical validity of the task's power inputs, evaluator isolation, external benchmark reproduction, physical safety or SOTA.
