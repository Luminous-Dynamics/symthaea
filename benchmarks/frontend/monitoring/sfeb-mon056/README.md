# MON-056 — Causal recovery-cut oracle v0.1

## Why a new contract

MON-055 deliberately uses a scalar transaction commit sequence for a compact ledger reference model. That is useful for business-state validation, but it is not a universal coordinate across PostgreSQL WAL, Kafka partitions, CDC connectors and downstream consumer snapshots. Kafka offsets are partition-local; PostgreSQL LSNs belong to a timeline; a consumer checkpoint is a third coordinate. Wall-clock timestamps do not solve this ordering problem.

MON-056 models a recovery cut as a vector of typed stream coordinates plus a directed happens-before graph. A candidate cut is valid only when it is downward-closed across required causal edges and does not split declared atomic groups.

## Implemented reference model

- Typed stream coordinates bind epoch/incarnation, inclusive start and exclusive end.
- Each graph node binds a stream, epoch, position, kind and optional atomic transaction group.
- Required edges encode explicit happens-before dependencies.
- Included successors cannot omit required predecessors.
- Declared atomic groups are all-in or all-out at the candidate cut.
- Epoch mismatches, duplicate positions, dangling nodes and cycles are detected.
- Missing cut/graph evidence remains indeterminate; definite contradictions dominate uncertainty.
- Wall-clock timestamps are retained for diagnostics but are never used to infer causality.
- A satisfied_by_base edge proof can represent a predecessor already committed in a separately verified base snapshot, but only when that predecessor is before the candidate stream range.
- Results and findings are deterministically ordered and bound into a versioned SHA-256 digest.

## Run

From oracle/: go test ./..., go test -race ./..., go test -count=50 ./..., go vet ./..., go build ./....

CLI: go run ./cmd/mon056-cut < ../fixtures/BASE-CAUSAL-CUT-v0.1.json

The CLI exits 0 for qualified, 2 for blocked/indeterminate and 1 for malformed input or execution failure.

## Disposition

- qualified: all supplied coordinates/edges/groups are known and consistent.
- blocked: the cut violates a known causal or atomicity rule, has epoch conflicts, duplicate positions or a required causal cycle.
- indeterminate: the graph or a required coordinate is missing/unknown. Unknown is not a pass.

This oracle cannot prove graph_complete=true; that assertion must be independently backed by source inventory and evidence provenance (MON-054). It cannot authenticate timestamps, LSNs, Kafka offsets or CDC receipts. The digest is a local Go JSON encoding, not RFC 8785 JCS and not a signature.

## Important limitation

The graph is supplied by an adapter and the evaluator checks only represented edges. Completeness of lineage is a distinct evidence claim. The corpus includes a deliberately incomplete graph case; removing an edge is not safely detected unless the adapter refuses to assert completeness.

## Next integrations

1. PostgreSQL WAL timeline + commit LSN + transactional outbox rows.
2. CDC connector snapshot markers and source offset lineage.
3. Kafka topic incarnation, partition epochs, read-committed exclusive offsets and transaction markers.
4. Consumer snapshot identity + applied offset vectors + deduplication state.
5. Live cross-system restore/replay and provider-native matched experiments.
