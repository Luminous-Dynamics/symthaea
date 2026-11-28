# MON-055 — Cross-system semantic recovery oracle v0.1

## Thesis

A restore that boots, passes storage checks, or replays without a transport error is not necessarily a correct recovery. MON-055 tests whether the recovered business state is semantically equivalent to the authoritative committed state at a declared transaction cut.

This is an adapter-free reference oracle. It consumes a typed source/capture/projection evidence contract and does not claim to discover or authenticate production evidence by itself.

## What is implemented

- Exact source-event identity and payload comparison against the committed transaction set at a known cut.
- Explicit source-inventory completeness and unknown-cut handling.
- Per-partition exclusive boundaries; consumer-group offsets are intentionally not accepted as a substitute for log capture boundaries.
- Detection of missing, duplicated, unexpected, aborted, uncommitted and post-cut events.
- Transaction closure for multi-event transactions.
- Per-partition offset uniqueness, range and order checks.
- Deterministic business-projection recomputation from initial balances and source deltas.
- Required outbox/inbox evidence and exactly-once business-effect cardinality after replay/deduplication.
- Stable findings, deterministic result digest, CLI, strict Draft 2020-12 input/manifest schemas, frozen scenario manifest and scaling benchmarks.

## Run

Run from the oracle directory: go test ./..., go test -race ./..., go test -count=50 ./..., go vet ./..., go build ./....

The CLI is: go run ./cmd/mon055-oracle < ../fixtures/BASE-TRANSFER-v0.1.json

The CLI exits 0 for qualified, 2 for blocked or indeterminate, and 1 for malformed input or execution failure. A nonzero semantic disposition is not a process error; inspect the emitted JSON findings.

## Disposition semantics

- qualified: all represented checks agree. This qualifies only the supplied reference inputs, not their authenticity or external completeness.
- blocked: at least one definite contradiction exists (e.g. missing committed event, duplicated delivery, post-cut event, projection mismatch, or duplicate business effect).
- indeterminate: evidence needed to decide is absent, unknown, or structurally unsupported. A definite block takes precedence over uncertainty so uncertainty cannot hide known corruption.

No probability or confidence score is emitted. Unknown is a first-class outcome, not a low-confidence pass.

## Important semantic boundaries

1. commit_sequence denotes the source transaction commit order used to define the recovery cut. It is not assumed to equal any Kafka offset.
2. required_end_exclusive and captured_end_exclusive are per-partition source-log boundaries. A consumer group's committed offset is not a substitute.
3. The source transaction inventory must already be independently complete. The oracle can reject inventory_complete=false; it cannot prove a caller's completeness assertion true. MON-054 owns the separate inventory/witness problem.
4. Events are compared exactly. Production adapters must preserve stable event identity, transaction binding, partition, offset, account, amount and effect identity; lossy normalization is not accepted.
5. The current projection oracle is a minimal integer-cent account ledger. It is not yet a generalized SQL constraint engine, order-state machine, inventory/WMS or multi-currency accounting model.
6. Outbox/inbox flags are assertions in the supplied evidence model. This prototype does not inspect a live database, Kafka broker, CDC stream, schema registry or transaction coordinator.
7. applied_count=1 models the final business effect, not one transport delivery. Duplicate transport delivery is acceptable only if consumer-side idempotency leaves exactly one business effect and has the required inbox/outbox evidence.
8. The result digest uses a domain-separated, length-prefixed binary encoding over the supplied input and result. It is deterministic for this contract version, but it is not a signature, timestamp authority, durable receipt, or cross-language canonicalization guarantee. JCS cross-language work remains MON-047/MON-052.

## Frozen corpus

fixtures/SCENARIOS-v0.1.json binds 22 scenario IDs to explicit mutations, expected dispositions and expected finding codes. oracle/scenario_test.go executes this manifest against the frozen positive transfer fixture. The positive control is required; an evaluator that blocks everything cannot pass.

## Validation boundary

Locally run checks validate the package and frozen corpus only. There is no live Postgres/Kafka adapter, no provider-native comparison, no cryptographic signature verification, no durable cross-service atomic admission, and no production authorization. Hosted workflow results must be reported separately.
