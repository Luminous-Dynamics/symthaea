# GameBench F6 Transition Receipt Adapter v0.1

Status: typed integration prototype; exact-head Rust qualification pending.  
Date: 2026-12-20  
Parent: GameBench/F6 PR #14138 -> transition receipt PR #14259  
Owner: issue #14647

## Purpose

This standalone crate consumes the real candidate-safe HiddenMechanicsEvidenceEvent returned by HiddenMechanicsGame::step_with_evidence and converts an actually applied F6 switch intervention into the shared transition receipt.

It has path dependencies on:
- symthaea-gamebench for the real F6 event and observation types;
- symthaea-gamebench-transition-bridge for forecast, SHA-256 observation/event commitments, budget/sequence checks and receipt validation.

No F6 source is copied into this crate. The hidden SwitchEffect is never read. The adapter only inspects the action, intervention_applied flag, and the candidate-visible before/after observations.

## Fail-closed mapping

- Accept only HiddenAction::UseSwitch under the canonical pull-switch / use-switch contract.
- Reject intervention_applied == false; movement and no-op switch attempts cannot be promoted into an intervention receipt.
- Require the switch to be available before the action, unavailable after, no movement, stable position, and exactly one visible gate opening.
- Derive the outcome solely from the visible gate-state delta: north-gate-open or east-gate-open.
- Require the contract to declare exactly both possible gate outcomes.
- Convert the real HiddenMechanicsObservation into the bridge's stable F6ObservationSnapshot and hash it with the shared domain-separated SHA-256.
- Require the episode cost budget to match F6's actual remaining-action count, and require the observed remaining-action count to decrement by exactly one.
- Require the trusted runner to pass its actual invocation ID as a separate argument; the candidate forecast cannot supply the receipt's invocation identity.
- Construct timestamps/sequences only from trusted EpisodeProgress; bind the candidate forecast to the same pre-observation, actual invocation, intervention and action.
- Delegate all transition receipt validation, event hashing and trace-chain advancement to the shared bridge.

A candidate-supplied forecast sequence is not proof of pre-registration. The trusted runner must attest that the forecast was actually appended before the F6 action was executed.

## Run

Install Rust 1.96.0 with rustfmt and clippy, then execute:

```bash
cargo fmt --manifest-path research/symthaea-gamebench-f6-transition-adapter-v0-1/Cargo.toml -- --check
cargo test --manifest-path research/symthaea-gamebench-f6-transition-adapter-v0-1/Cargo.toml --locked --all-targets
cargo clippy --manifest-path research/symthaea-gamebench-f6-transition-adapter-v0-1/Cargo.toml --locked --all-targets -- -D warnings
```

## Authored tests and claim boundary

The current source contains 13 authored Rust tests covering north/east gate transitions, no-op switch rejection, movement rejection, inconsistent evidence, action-budget continuity, outcome vocabulary, fixed action/intervention identity, pre-state binding, forecast identity, runner invocation binding, empty/mismatched invocation rejection, and deterministic receipt replay.

Exact-head duplicate runs [50647808616](https://github.com/Luminous-Dynamics/symthaea/actions/runs/50647808616) and [50647804699](https://github.com/Luminous-Dynamics/symthaea/actions/runs/50647804699) both passed formatting, all 13 tests (13 passed, 0 failed), and strict Clippy with `-D warnings`. Passing these tests qualifies only the typed F6 adapter and its deterministic protocol mapping. It would not authenticate the game runner, prove real-world causal validity, demonstrate candidate performance, establish physical safety, reproduce external benchmark leaderboards, or establish SOTA.
