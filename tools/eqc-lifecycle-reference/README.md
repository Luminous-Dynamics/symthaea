# EQC Capability Lifecycle Reference

**Status:** test-only reference state machine and synthetic benchmark contract. It is not a production authorization service, evidence registry, freshness service, or capability qualification engine.

## Purpose

This crate supplies a deterministic reference model for EQC-LIFECYCLE-001. It exercises:

The current reference source contains **30 authored unit/adversarial tests**. These are reference cases, not benchmark results; compilation and execution remain subject to the exact-head CI run.

- exact claim/scope/graph revision and event-frontier binding;
- ordered, non-duplicated owner-classified lifecycle events;
- explicit no-impact evidence versus unknown impact;
- predicate-scoped invalidation;
- fail-closed handling of unknown impact;
- suspension for expired authority, retracted sources, counterexamples, incidents, and observer/verifier downgrades;
- terminal handling for authority revocation;
- targeted revalidation bound to owner-authenticated evidence, observer level, independent replay, and exact event frontier;
- point-of-use rejection on stale claim, graph, event frontier, scope, or insufficient observer level;
- immutable identity for the historical qualification.

It intentionally does **not** infer impact from an absent dependency edge, authenticate a real observer, establish that a dependency graph is complete, or grant authority to dispatch real actions. The caller-provided impact resolution is a test input; real integrations must receive an independently admitted owner disposition.

## Run

From this directory:

```sh
cargo fmt --all -- --check
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
```

The repository CI workflow runs these commands with the pinned Rust 1.96.0 toolchain for changes to this crate and performs JSON parse/fixture-reference smoke checks for the public episode files. Those smoke checks are not a complete Draft 2020-12 schema-validation claim.

## Deliberate trust model

- `L0SelfReported` is never sufficient for the default revalidation or point-of-use paths.
- The default research policy requires L1 host-observed evidence and independent replay.
- L2 is represented as a stronger observer level but is not claimed as implemented or hardware-attested here.
- Owner identity, authentication markers and evidence digests are test-fixture fields only. Digest shape is checked, but a digest is not proof of origin, and the boolean owner marker is not cryptographic authentication. Production trust must come from distinct #14076 owner, observer and verification boundaries.
- Suspended, revoked and indeterminate predicates cannot be cleared by an ordinary revalidation receipt. They require separate owner adjudication, new authority/source admission, trust repair, or dependency-graph repair and a new state transition.
- Every revalidation is scoped to the exact claim revision, scope, graph revision and observed event frontier. New intervening events make it stale.

The unit tests are adversarial reference cases, not benchmark results. No result from this crate grants deployment, clinical, physical, financial or institutional authority.
