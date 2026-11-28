# MON-055 Recovery Semantics Contract v0.1

## Recovery claim

A claim under this contract is scoped to a target business projection, an independently asserted source inventory, and a known source transaction cut. It is not a generic claim that a VM or database is restored.

## Reference state

Let S be the source transaction inventory and c the declared commit-sequence cut. The expected committed event set is:

E(c) = union(tx.events for tx in S where tx.state = committed and tx.commit_sequence <= c).

Aborted and uncommitted transactions are never part of E(c). Committed transactions after c are outside the recovery image. For each committed in-cut transaction, all source events are required; a partially present transaction is not a valid recovered state.

## Captured state

Let C be captured events, grouped by stable event ID. For every e in E(c), exactly one captured event with an identical semantic payload must exist. Every captured event must map to a source event in E(c). Duplicate IDs, offset collisions, per-partition order regressions and boundary violations are contradictions.

For partition p, the source supplies an exclusive required end R[p] and capture evidence supplies an exclusive captured end K[p]. Both must be known, non-negative and K[p] >= R[p]. Source events must have offsets in [0, R[p]); captured events must have offsets in [0, K[p]). This contract does not infer completeness from the maximum offset alone: the boundary itself must be explicitly evidenced.

## Business projection

For the v0.1 account-ledger projection, expected state is:

B_expected[a] = B_initial[a] + sum(e.delta_cents for e in E(c) where e.account_id = a).

The recovered projection must match this map exactly, including absence of extra accounts. Integer overflow makes the reference result indeterminate; it must not wrap.

## Cross-system delivery

For every source event marked requires_delivery, exactly one effect-application record must exist. It must report one final business application and both outbox and inbox/deduplication evidence. An effect without a committed in-cut source event is a ghost effect. This v0.1 rule does not yet establish atomicity between an actual database transaction and an actual broker; it specifies the evidence contract an adapter must satisfy.

## Result precedence

Definite contradiction => blocked.
No definite contradiction but missing/unknown required evidence => indeterminate.
Only complete agreement across all represented checks => qualified.

qualified is not a statement of source authenticity, cryptographic custody, target authorization, or production readiness. Those are independent claims and remain outside this prototype.

## Planned extensions

- SQL constraints, foreign keys, unique constraints, materialized-view convergence and schema migration lineage.
- Outbox/inbox transaction binding to database LSN / broker offset and coordinator transaction identity.
- Multi-partition snapshot cuts with vector clocks or explicit consistent-cut proofs.
- Multi-currency conservation, transfer pairs, fees, refunds, inventory and order state machines.
- CDC gap/overlap and compaction semantics, tombstones, retention windows and schema evolution.
- Live Postgres + Kafka integration and matched native restore-validation baseline.

## Result digest

The result digest is SHA-256 over a domain-separated, length-prefixed binary encoding of the contract input and result. It binds slice ordering and all map entries (map keys are sorted). The encoding is versioned and local to this contract; it is not RFC 8785 JSON Canonicalization Scheme, a digital signature, or a substitute for authenticated custody.
