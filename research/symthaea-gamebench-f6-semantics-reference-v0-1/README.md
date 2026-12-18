# GameBench F6 Independent Semantic Reference v0.1

This standalone Rust crate provides a separately authored transition interpreter for the finite F6 hidden-mechanics fixture. It depends on the production GameBench crate only for public data types and as the system under test. Its reference implementation does not call the production `HiddenMechanicsGame::step`, `adjacent`, or any other transition helper.

## What it checks

- All three hidden effects (`OpenNorthGate`, `OpenEastGate`, `OpenNeitherGate`).
- Identical initial candidate-visible observations.
- Switch use, repeated use, and unavailable-switch attempts.
- North/east gate geometry, blocked moves, bounds and every attempted action consuming budget.
- Observation/state consistency and terminal status after every transition.
- Goal success taking precedence over the action limit on the same step.
- Post-terminal action rejection.
- Every action sequence of length budget + 1 for budgets 3, 4 and 5 (five-action alphabet), which covers every shorter prefix and one post-terminal attempt.
- Mutation controls for gate state, action cost, intervention flags, observations and terminal status.

The expected exhaustive suite covers 58,125 full-length action sequences. It is a differential conformance test, not an independent proof of physical-world correctness, signer authorization, binary identity, or challenge-generation custody.

## Commands

```sh
cargo fmt --manifest-path research/symthaea-gamebench-f6-semantics-reference-v0-1/Cargo.toml -- --check
cargo test --manifest-path research/symthaea-gamebench-f6-semantics-reference-v0-1/Cargo.toml --all-targets
cargo clippy --manifest-path research/symthaea-gamebench-f6-semantics-reference-v0-1/Cargo.toml --all-targets -- -D warnings
```

This local environment does not contain Cargo/rustc/rustfmt. The source has therefore not been compiled here. Exact-head CI must execute the commands above before this crate is treated as qualified.
