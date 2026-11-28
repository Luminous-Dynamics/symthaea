# GameBench F6 Authenticated Events v0.1

**Status:** implementation draft; source authored, not yet compiled or executed  
**Parent environment:** `research/symthaea-gamebench-v0-1/` (GameBench F1–F6)  
**Authoritative transition:** `HiddenMechanicsGame::step` in `src/hidden_mechanics.rs`

## What is implemented in source

This standalone crate wraps the actual F6 game and emits a versioned, canonically encoded, BLAKE3-hashed and Ed25519-signed event after each successful environment step.

The event binds:
- environment source revision, run, episode, sequence and invocation;
- typed action and stable action/intervention identifiers;
- issue, application and observation logical steps;
- candidate-visible pre/post observations and their digests;
- public outcome, movement/intervention flags and terminal status;
- one consumed action-budget unit and remaining budget;
- previous event hash, event hash and executor signature.

The chain verifier rejects wrong sequence, chain links, run/episode/revision changes, unsupported schema, invalid action mapping, impossible F6 timing/resource accounting, digest mismatch, event-hash mismatch and invalid signature.

The replay verifier reconstructs the authoritative F6 world using evaluator-held `SwitchEffect`, then calls the same `HiddenMechanicsGame::step` function for every recorded action. It checks complete canonical event equality after each transition. The event schema does not contain `SwitchEffect`; no second F6 simulator is implemented.

## Important trust boundary

The executor holds the signing key and must run outside the candidate's security boundary. The crate does not create an OS sandbox, authenticate key provisioning/revocation, or prove that an arbitrary source-revision string identifies the loaded binary. A same-process wrapper is a testable integration boundary, not production isolation.

This crate currently stops at authenticated F6 event capture and replay. It does not yet convert these events into PR #14259's `EnvironmentTransitionEvent` / `TransitionReceipt`; that adapter is the next seam after the parent bridge is available on the same integration base. It does not replace canonical run accounting (#10314).

## Authored tests

Tests cover paired hidden worlds, public outcome separation, Ed25519 signatures, event-chain integrity, deterministic replay, wrong-key/wrong-mechanism rejection, tampering, duplicate invocation rejection before mutation, exact action-cost accounting, reordering/duplication, and blocked actions.

**Authored is not executed.** Exact-head formatting, Rust 1.96 compilation, tests, strict Clippy, independent review and process-isolation review remain required. No benchmark result, SOTA claim, physical-safety claim or external qualification is made.

## Run

```bash
cargo fmt --manifest-path research/symthaea-gamebench-f6-receipts-v0-1/Cargo.toml -- --check
cargo test --manifest-path research/symthaea-gamebench-f6-receipts-v0-1/Cargo.toml --all-targets
cargo clippy --manifest-path research/symthaea-gamebench-f6-receipts-v0-1/Cargo.toml --all-targets -- -D warnings
```
