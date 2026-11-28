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
- previous event hash, transition-trace digest, full event hash and executor signature.

The chain verifier checks contiguous sequence and chain links, caller-supplied trusted run/episode/source-revision context, optional expected event count and final hash checkpoints, duplicate invocation IDs, resource continuity, unsupported schema, action/intervention binding, F6 logical timing and action-budget accounting, observation digests, transition-trace digests, full event hashes and Ed25519 signatures. Hexadecimal digest accessors expose the four commitments needed by the adapter. After full chain verification against trusted run context and deterministic replay, `verify_f6_replay_and_project` emits a typed bridge-shaped projection with episode/invocation/intervention/action identity, side-effect class, timings, pre/post digests, outcome, actual cost, full event digest and transition-trace digest. The trusted verification context must come from the canonical run manifest/ledger, not from the event stream or candidate.

The replay verifier reconstructs the authoritative F6 world using evaluator-held `SwitchEffect`, then calls the same `HiddenMechanicsGame::step` function for every recorded action. It checks complete canonical event equality after each transition. The event schema does not contain `SwitchEffect`; no second F6 simulator is implemented. The transition-trace digest is a separate, domain-separated commitment to transition semantics, included in and authenticated by the full signed event. It is not an independent signature or independent source of provenance.

## Important trust boundary

The executor holds the signing key and must run outside the candidate's security boundary. The crate does not create an OS sandbox, authenticate key provisioning/revocation, or prove that an arbitrary source-revision string identifies the loaded binary. A same-process wrapper is a testable integration boundary, not production isolation. Invocation deduplication is currently in-memory only; it does not survive process restart. There is also a mutation-to-signing crash window: a production executor needs a durable write-ahead intent/event journal, crash recovery and unknown-outcome reconciliation before claiming exactly-once mutation.

The crate emits a bridge-shaped transition projection only after full chain verification and deterministic replay; it does not directly depend on or instantiate PR #14259's `EnvironmentTransitionEvent` / `TransitionReceipt` types because the two branches do not yet share an integration base. The final typed conversion and application through `validate_and_apply_transition` remain the next adapter seam. This PR is stacked on PR #14138 for its actual F6 environment dependency. It does not replace canonical run accounting (#10314).

## Authored tests

Eleven authored tests cover paired hidden worlds, public outcome separation, Ed25519 signatures, event-chain integrity, deterministic replay, wrong-key/wrong-mechanism rejection, tampering, transition-trace commitment binding, digest formatting, duplicate invocation rejection before mutation and in a signed stream, expected run/checkpoint binding, truncated-stream rejection, resource continuity, exact action-cost accounting, reordering and blocked actions.

**Authored is not executed.** Exact-head formatting, Rust 1.96 compilation, tests, strict Clippy, independent review and process-isolation review remain required. No benchmark result, SOTA claim, physical-safety claim or external qualification is made.

## Run

```bash
cargo fmt --manifest-path research/symthaea-gamebench-f6-receipts-v0-1/Cargo.toml -- --check
cargo test --manifest-path research/symthaea-gamebench-f6-receipts-v0-1/Cargo.toml --all-targets
cargo clippy --manifest-path research/symthaea-gamebench-f6-receipts-v0-1/Cargo.toml --all-targets -- -D warnings
```
