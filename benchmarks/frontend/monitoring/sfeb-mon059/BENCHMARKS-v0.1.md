# MON-059 consumer-group effect/offset benchmark v0.1

Targets are research criteria, not vendor measurements. Local Go figures are reference-evaluator microbenchmarks, not Kafka throughput or p95 service latency.

## Safety gates

| Measure | Target |
|---|---:|
| Offset advanced before committed DB effect | 0 accepted |
| More than one effect per event ID | 0 accepted |
| Same effect key reused across source events | 0 accepted |
| Conflicting payload under event ID | 0 accepted |
| Processing from stale/unassigned generation | 0 accepted |
| Aborted/uncommitted record delivered under read_committed | 0 accepted |
| Duplicate no-op before original durable effect | 0 accepted |
| Accepted recovery cut beyond LSO | 0 |
| False-qualified sealed challenge | 0 |
| Positive controls wrongly blocked | 0 |
| Always-blocked/always-indeterminate grader mutants passing | 0 |

## Local reference-evaluator results

Go 1.23.2, Linux amd64, AMD EPYC 9V74, GOMAXPROCS=4, 3 one-shot samples per size, precomputed raw-input digest, synthetic one-partition vector. Measurements include MON-038 receipt-boundary, MON-032 closure receipt, event/ownership/effect/offset checks. They exclude JSON parse, hashing, broker capture, DB readback and evidence export.

| Records | Observed range | Descriptive median | Cumulative allocation/op |
|---:|---:|---:|---:|
| 1K | 0.59–0.73 ms | 0.68 ms | 0.26 MB |
| 10K | 5.68–7.63 ms | 6.52 ms | 2.39 MB |
| 100K | 83.2–101.2 ms | 84.3 ms | 22.5 MB |
| 1M | 1.64–2.35 s | 1.83 s | 273.4 MB |

A separate compiled test-binary run at 1M reported 485,264 KiB maximum RSS and 2.40 s wall time. This includes synthetic in-memory input plus evaluator, but not JSON parsing/raw JSON buffer. This is not p95, production SLA or live Kafka benchmark. The proposed evaluator-only target (<5s, <1GB peak RSS at 1M) is met; end-to-end overhead remains unmeasured.

## Required live measurements

Record pinned source/binary and broker images; Kafka cluster/topic incarnation/config; MON-038 range manifests; group generation/member/assignment; LSO/HW/log-start/leader epochs; MON-032 report bytes/digest; source inventory and payload digests; DB inbox/projection/effect-journal; commit-to-effect, effect-to-offset, replay/catch-up latency; rebalances, DB retries/aborts and offset commit failures; p50/p95/p99 latency; CPU/RSS/WAL/storage/broker bytes; every timeout, indeterminate run and operator intervention.

## SOTA comparison arms

1. Native Kafka manual-commit consumer + atomic DB inbox, same DB and workload.
2. Kafka transactional consume-transform-produce where the business state remains inside Kafka's transaction boundary.
3. Debezium at-least-once PostgreSQL source.
4. Debezium Kafka Connect source EOS where documented worker/connector prerequisites are met.
5. Provider-native recovery tests plus the same independent semantic/effect oracle.

Compare identical source state, event/effect truth manifests, fault seeds, hardware limits and failure schedules. Report false-qualified, false-blocked and indeterminate rates separately. Do not compare messages/s, DB TPS and evaluator nanoseconds as a composite score. No SOTA/superiority claim before preregistered matched trials, sealed holdouts, uncertainty intervals, equal resource budgets and independent reproduction.
