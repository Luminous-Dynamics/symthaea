# MON-058 — Transactional effect continuity benchmark v0.1

**Targets below are proposed, not measured.**

## Correctness gates

| Measure | Target |
|---|---:|
| Seeded missing outbox events detected | 100% |
| Conflicting event-ID reuse accepted | 0 |
| Ledger/outbox source-transaction mismatches accepted | 0 |
| Inbox/projection/effect split after forced failure | 0 |
| Exact redelivery causing a second effect | 0 |
| Distinct event IDs sharing an effect key accepted | 0 |
| Positive controls wrongly blocked | 0 |
| False-qualified held-out challenges | 0 |

## Experimental measurements

Record per run: PostgreSQL, Kafka, Debezium and consumer image digests; source commit; host and volume identities; WAL LSN/timeline; Debezium offset and transaction metadata; topic/partition start and end offsets; batch size and transaction count; raw source and CDC artifacts; consumer inbox/projection/effect readbacks; fault injections; p50/p95/p99 capture lag and replay duration; CPU, RSS, storage, bytes and operator interventions.

Do not infer reliability from repeated runs of the same frozen fixture. Distinguish independent resets, hosts and fault seeds. Report numerators, denominators and confidence intervals.

## Scale matrix

Run 1, 10, 100, 1k, 10k and 100k outbox events per transaction where practical; then add multi-transaction campaigns with explicit per-XID commit-boundary manifests. Report source insert throughput, CDC throughput, commit-to-observed latency, replay throughput, consumer statement latency and evidence overhead separately. The manual JSONL replay harness is a correctness reference, not an optimized production consumer; do not compare its latency to native consumer throughput.

## SOTA comparison design

Compare native PostgreSQL logical replication and WAL/PITR; Debezium at-least-once and supported Kafka Connect source exactly-once configuration; a Kafka transactional consumer with database inbox/idempotency; and a native transactional-outbox relay. All receive the same source workload, recovery points, duplicate/loss/conflict seeds, hardware budget and independent truth oracles.

The advantage hypothesis is fewer false-qualified recovery claims through end-to-end source/event/effect binding, not higher raw Kafka or PostgreSQL throughput. No superiority claim before preregistered matched trials, sealed holdouts, confidence intervals, resource accounting and independent reproduction.
