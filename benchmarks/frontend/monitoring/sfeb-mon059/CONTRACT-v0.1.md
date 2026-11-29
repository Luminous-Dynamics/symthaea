# MON-059 — Consumer-group / database-effect boundary oracle v0.1

**Status:** Go reference evaluator, strict decoder, frozen fixtures, fault matrix and scale benchmarks implemented. Real Kafka consumer-group/offset tests, live DB transactions, hosted CI and independent review remain pending.

## Claim

For a declared Kafka topic incarnation and MON-038-bounded partition vector, every source-committed record under the cut has exactly one durable business effect. Re-delivery may happen, but a duplicate no-op is acceptable only after the original effect is durable. A cumulative consumer-group offset must never pass a committed source record before its corresponding database effect commits.

This is effect-once safety under explicit identity, retention, DB atomicity and evidence assumptions. It is not exactly-once transport or a distributed atomic commit between Kafka and an arbitrary database.

## Three distinct transitions

1. Delivery: a consumer member receives a Kafka record.
2. DB resolution: the inbox/projection/effect-journal transaction commits, rolls back, rejects or observes a duplicate.
3. Offset commit: the Kafka group coordinator durably stores a next offset.

For a committed record the required order is delivery → DB transaction start → DB effect commit → offset commit covering the record. Crashing between the DB commit and offset commit produces a replay; the inbox/idempotency constraint must make that replay a no-op. Offsets committed first can lose business effects and block.

## Identity and evidence boundary

v0.1 evaluates one topic per input and requires cluster ID, topic name, immutable topic ID, topic configuration digest, partition count, MON-038 partition-vector digest, every partition range manifest, log-start/LSO/high-watermark/leader-epoch observations, capture completeness and cleanup policy. It also requires a MON-032 transaction-closure disposition and SHA-256 over the exact report bytes.

A topic recreated under the same name has a different incarnation. Partition number and offset alone are not sufficient identity. Missing partition inventory or required digests is indeterminate. Compacted topics do not qualify exact historical-record completeness. read_committed visibility is bounded by LSO; LSO below HW indicates an unresolved transaction visibility boundary. Kafka offsets are not assumed contiguous because aborted transactions and control markers can consume offsets without appearing as business records to a read_committed consumer.

MON-038 owns the partition vector. MON-032 owns Debezium BEGIN/END closure, operation-scoped txID:LSN, END.event_count, data-collection counts and total ordering. Do not coerce PostgreSQL xid8 into Debezium's composite transaction ID. MON-058 supplies source outbox and consumer effect evidence. MON-056/057 compose typed coordinates and required proof roles.

## Rebalance semantics

Delivery and DB transaction start must occur during the recorded member/generation ownership interval. A DB transaction that started while the member owned the partition may resolve after revoke; record it as an in-flight completion. The next owner may receive the record again but must observe a durable duplicate no-op. Starting new work after ownership ends or committing offsets as a stale generation blocks.

This evaluator checks supplied history. It does not itself prove broker fencing or perform a rebalance.

## Dispositions

- qualified: complete evidence, exactly one effect per committed event, post-effect duplicate no-ops only, valid ownership, monotonic offsets and exact cut reached within LSO.
- blocked: early offset commit, duplicate effect, identity/payload/effect-key conflict, processing aborted/uncommitted data, stale ownership, overlapping ownership, offset regression or group offset beyond LSO/cut.
- indeterminate: incomplete source inventory, missing MON-038/032 report, unknown transaction visibility, missing ownership or group position, unstable capture, unavailable evidence, or group not yet at cut.

A block takes precedence over unknown evidence. No result grants production permission.

## Receipt boundary

The CLI hashes exact raw input bytes with a domain-separated SHA-256. The library canonical digest is a unit-test helper. The result digest binds the input digest and findings. Neither digest authenticates who supplied the evidence or when; custody/signatures and signer authority remain MON-026/027/041 responsibilities.

## Exclusions and follow-up

v0.1 does not include a live Kafka client, committed-offset API observer, PostgreSQL consumer adapter, offset commit acknowledgement test, real rebalance callback capture, DB isolation validation, cryptographic evidence authentication, multi-topic composition or production authorization. The next adapter should use a manual-commit Rust client, disable auto offset store/commit, capture actual assignment/revocation and broker-confirmed committed offsets, and persist the database inbox/effect transaction before committing the Kafka offset.
