# MON-056 provenance

- Contract: MON-056-v0.1.
- Fixture: synthetic PostgreSQL timeline + outbox + Kafka topic/partition causal DAG; no production data.
- Runtime: Go standard library only, module declares Go 1.23.
- Scope: in-memory vector-cut and dependency-closure reference oracle.
- Not included: live Postgres/Kafka/CDC adapter, signed evidence verification, base snapshot attestation, distributed transaction recovery, or production authorization.
- Required local checks: gofmt, tests, race tests, 50 repeated tests, vet, build.
