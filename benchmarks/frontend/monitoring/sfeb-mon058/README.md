# MON-058 — Transactional effect continuity

This workstream builds on MON-025 and exercises:
1. source mutation and outbox insertion in one PostgreSQL transaction;
2. a separate Debezium connector and topic prefix;
3. source-to-topic event and transaction-ID reconciliation;
4. consumer inbox, projection and effect journal in one SQL statement;
5. injected rollback after inbox insertion and exact replay;
6. independent source-vs-consumer projection readback.

The consumer is a distinct PostgreSQL process and volume on the same Docker host. It is not a second failure domain. The harness replays exported topic envelopes; real consumer-group offset/acknowledgement semantics remain out of scope.

Use the MON-025 README for prerequisites. Run its static-preflight.sh before attempting live services. Live execution is not claimed until each scenario has a real receipt.
