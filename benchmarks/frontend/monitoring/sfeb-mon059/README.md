# MON-059 — Consumer-group recovery and effect/offset boundary

MON-059 is a Go reference evaluator for the safety relation among Kafka delivery, an external database business-effect commit, and the Kafka consumer-group offset commit.

It binds one-topic inputs to MON-038 partition-vector receipts and MON-032 Debezium transaction-closure reports. It models consumer generation/member ownership, in-flight transaction completion after revoke, duplicate replay, business-effect identity, transaction visibility, LSO and monotonic cumulative offset commits.

## Run

```sh
bash CHECKS.sh
go build -o /tmp/mon059-oracle ./cmd/mon059-oracle
/tmp/mon059-oracle oracle/testdata/LOST-ACK-REPLAY-v0.1.json
```

The CLI exits 0 for qualified, 2 for blocked/indeterminate, 65 for malformed input and 66 for a missing file.

## Scope

This is a reference evaluator, not a real Kafka consumer. It does not authenticate the broker, consumer group, source inventory, database or proof reports. The MON-038 and MON-032 digests bind exact evidence bytes but do not establish their origin. A separate Rust/rust-rdkafka live adapter and real PostgreSQL/Kafka fault campaign remain pending. No production authorization is issued.
