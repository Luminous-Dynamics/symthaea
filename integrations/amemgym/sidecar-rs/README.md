# MACE AMemGym Rust sidecar protocol v0.1

**Status:** typed Rust JSONL server library with a runtime trait and mock-runtime tests. It is not yet a concrete Symthaea/MACE model runtime or production executable.

## Runtime implementation point

A concrete Symthaea integration implements MaceRuntime using the approved MACE evidence-ingress, use-time revalidation, memory and decision pipeline. Generic shell query or semantic-search calls must not be substituted for typed memory/evidence operations.

## Contract guarantees

- Versioned JSONL protocol, strictly increasing request IDs, 16 MiB bounded line reader, structured errors.
- Strict operation payloads reject unknown fields; initialization cannot carry API-key/authorization fields.
- Episode reset recomputes the persistent-state digest and rejects changes to long-term memory.
- answer_question uses an immutable trait method and verifies the persistent-state digest is unchanged before/after.
- Save/load paths canonicalize beneath the AMemGym item output root, including symlink resolution.
- State digests must be lowercase SHA-256 hexadecimal.

## Build and test

```bash
cargo test --manifest-path integrations/amemgym/sidecar-rs/Cargo.toml
cargo clippy --manifest-path integrations/amemgym/sidecar-rs/Cargo.toml --all-targets -- -D warnings
```

Mock-runtime tests validate protocol behavior only. They do not show that a real MACE runtime has been wired to this interface.