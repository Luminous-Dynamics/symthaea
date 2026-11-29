# MON-058 — Transactional effect continuity v0.1

**Status:** source implementation and deterministic replay harness are proposed on a branch stacked on MON-025. Live PostgreSQL/Kafka execution, hosted CI and independent review remain pending.

## Claim

For a declared batch, each business mutation and its outbox row are committed by the same PostgreSQL transaction. CDC contains exactly the source-declared outbox events and preserves their payload and source-transaction binding. Applying those events to the consumer atomically creates an inbox receipt, updates a business projection and appends one effect-journal entry. Exact redelivery must not create a second effect; conflicting reuse of an event identity must be rejected.

This is at-least-once delivery plus idempotent-effect assurance, not universal exactly-once transport or distributed atomic commit.

## Topology and failure-domain boundary

- Source PostgreSQL is the existing MON-025 PostgreSQL 18/19 service.
- Debezium and Kafka are the existing MON-025 single-node services.
- The consumer is a separate PostgreSQL 18.7 process with its own named volume and loopback-only port.
- Both source and consumer run on one Docker host. This does not qualify independent hosts, regions, identity roots, administrators, storage fabrics or common-cause resilience.
- MON-054 owns inventory and declared witness independence; MON-056 owns vector cuts and causal closure; MON-057 owns composite disposition.
- The consumer harness replays captured Kafka topic envelopes through SQL. It is not yet a Kafka consumer-group process and does not test offset commits, rebalances or fencing.

## Source evidence

The prepare script adds a textual source_xid defaulted from PostgreSQL pg_current_xact_id() (xid8). Historical ledger rows remain NULL: the migration must not attribute their creation to the migration transaction. It creates an outbox table and an insert/update trigger requiring the source row's xid8 to equal the current top-level transaction ID, the batch identity to match, and the payload to be reconstructed canonically from the source ledger row. A later transaction cannot attach an outbox event to an older row by copying an ID. The seed script inserts ledger rows and outbox records in one explicit source transaction. The xid8 value is a durable source-side join key; it is not the same representation as Debezium's transaction metadata ID, which includes the PostgreSQL transaction ID and an LSN.

The payload includes stable event identity, batch, account, integer-cent delta and effect key. The CDC verifier compares a source-generated manifest to topic readback, reporting exact duplicate deliveries separately while rejecting missing, extra, conflicting and mismatched events. Before it can pass, the source query must also prove no ledger row lacks an outbox row or xid8, no ledger/outbox transaction or batch identity differs, no payload differs from the canonical source-row projection, and no outbox row lacks its source row. The current batch profile expects one source xid8. Although the connector requests Debezium transaction metadata, v0.1 does not yet consume and reconcile its BEGIN/END topic or per-event total_order; this is explicitly deferred to MON-059. Debezium only provides transaction metadata for transactions that occur after the connector is deployed, so the first snapshot is not a historical transaction-boundary witness.

## Consumer evidence

The consumer schema has three tables: consumer_inbox, account_projection and effect_journal. Its apply function performs inbox insertion, projection update and effect-journal append in one PostgreSQL statement. An injected exception after inbox insertion tests statement rollback. The harness then applies the event and replays the batch. Identical replay is a no-op; event ID reuse with a different payload digest raises an error.

## Required sequence

1. Start MON-025 source/Kafka/Connect and provision its least-privilege connector login.
2. Run scripts/prepare-mon058.sh 18 (or 19).
3. Register scripts/register-mon058-connector.sh 18 (or 19).
4. Start scripts/start-mon058-consumer.sh.
5. Seed an unused batch using scripts/seed-mon058-batch.sh 18 BATCH_ID COUNT.
6. Reconcile source events with Kafka using scripts/verify-mon058-cdc.sh 18 BATCH_ID RUN_ID.
7. Apply, trigger the rollback control and replay using scripts/apply-mon058-batch.sh BATCH_ID PATH_TO_OUTBOX_EVENTS_JSONL.
8. Compare source and consumer projections using scripts/verify-mon058-projection.sh 18 BATCH_ID.

Use a fresh isolated Compose project/volume for initialization changes. Docker initialization scripts do not rerun against an existing PGDATA volume. Never use production credentials or data. A volume on which the earlier prototype migration already backfilled every ledger row with the migration XID must be discarded and recreated for this challenge; the verifier cannot safely distinguish fabricated migration attribution from a legitimate original transaction.

## Disposition

- Definite contradiction (missing source event, orphan outbox event, event-ID conflict, projection mismatch or effect-key collision) is blocked.
- Missing connector/readback/consumer evidence is indeterminate. Connector health is not event completeness.
- A complete positive synthetic batch can qualify only after source-to-CDC reconciliation, successful rollback control, idempotent replay and independent consumer projection/effect readback.
- No result grants production permission. Custody, source completeness, causal closure, dependency validity, freshness and independent review remain separate proof obligations.

## Exclusions

v0.1 does not establish real Kafka group commits, offset acknowledgement, rebalances, cross-host/region independence, multi-broker durability, PostgreSQL HA, multi-transaction batches, multi-tenant authority, payment-provider effects, cryptographic observation authenticity, or a complete MON-054/055/056/057 proof adapter.

## Fault corpus and validation

MON058-FAULT-MATRIX-v0.1.json defines 13 positive, negative and indeterminate control seeds. The same-transaction trigger rejects late outbox insertion for historical or previously committed ledger rows. The manifest is a seed corpus, not a test result. Static preflight checks JSON and shell syntax; live integration is not claimed until every named scenario is actually exercised and the evidence is hashed.


## Follow-up

MON-059 (#14371) adds a real Kafka consumer-group process, database-commit/offset-commit crash tests, rebalance/fencing controls, and reconciliation of Debezium transaction metadata into MON-056 typed partition/source cuts. MON-051 (#14286) owns the preregistered matched cross-vendor experiment.


## Follow-up

MON-059 (#14371) adds a real Kafka consumer-group process, database-commit/offset-commit crash tests, rebalance/fencing controls, and reconciliation of Debezium transaction metadata into MON-056 typed partition/source cuts. MON-051 (#14286) owns the preregistered matched cross-vendor experiment.
