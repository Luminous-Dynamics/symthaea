# MON-055 Benchmark Protocol v0.1

## What this benchmark measures

The prototype is a semantic correctness oracle over preassembled evidence. Benchmarks must not conflate its evaluator performance with end-to-end restoration time or claim a provider comparison before live adapters exist.

### Track A — frozen semantic conformance

Run the 22-case corpus exactly as committed. Report per-case disposition/finding, positive-case pass rate, seeded-critical-fault detection and mutation survival. Gate: 100% exact expected disposition/finding on this corpus; zero critical false qualifications; positive controls must qualify.

### Track B — evaluator mutation qualification

Mutate each required field and each check branch: remove source event, change event payload, duplicate captured event, alter transaction state/cut, hide a partition boundary, truncate capture, add ghost projection account, alter projected value, remove inbox/outbox, duplicate effect application, inject unknown IDs and remove positive evidence. A mutation score is valid only if the mutation is detected by the expected check. Equivalent mutants must be documented; do not silently drop survivors.

### Track C — scale and resource use

go test -bench BenchmarkEvaluate -benchmem measures 100 / 1,000 / 10,000 / 100,000 committed one-event transactions across four partitions, including source inventory, capture, projection and effect evidence. Record Go version, OS/arch, CPU, commit SHA, ns/op, B/op, allocs/op, benchmark duration and at least 10 independent process runs. Report median and p95 across runs; one go test invocation's sub-benchmark repetitions are not independent machine/process samples.

Scale targets for a later optimized implementation (aspirational, not passed):

- 10k events: p95 evaluator wall time under 100 ms on a pinned reference runner.
- 100k events: p95 under 1 s; peak working memory under 1 GiB.
- 1M events: streaming evaluation under 10 s and under 2 GiB, with equivalent dispositions and findings.
- 0 false-qualified outputs on the frozen and independently held-out critical controls.

These are engineering targets, not SOTA claims. Publish hardware and implementation details before judging them.

### Track D — live-system recovery

Not implemented. Future adapters must compare at least:

1. provider-native restore validation only;
2. provider-native validation plus application checks;
3. independent database semantic oracle;
4. independent event-log/offset oracle;
5. combined transaction-cut + projection + outbox/inbox oracle.

Use matched source snapshots, fault seeds, resource budgets, recovery points and blind workload graders. Include PostgreSQL-only, Kafka-only, then combined Postgres/Kafka/outbox/inbox. Measure false qualification, false block, indeterminate coverage, time-to-detect, restore/replay time, RPO/RTO, operator time and total compute/storage cost. Never compare different source states or different injected faults as if they were matched trials.

## Statistical rules

- Separate task coverage from conditional correctness; an evaluator that abstains on all cases has zero useful coverage.
- Report exact numerators and denominators, case-level errors and confidence intervals.
- Cluster by independent source/environment family; repeated replays of one fixture are not independent samples.
- Zero failures in a small fixture corpus does not establish a production reliability rate.
- Freeze evaluator and oracle before opening holdouts. Grader mutation tests precede any leaderboard.

## Initial local smoke (not a qualification result)

Environment: Go 1.23.2, linux/amd64, Intel Xeon Platinum 8573C. Command: go test -run '^$' -bench '^BenchmarkEvaluate$' -benchmem -benchtime=500ms -count=3. After switching to a custom streaming digest and reducing per-event allocations, observed sub-benchmark samples were:

| Transactions | Observed ns/op range | B/op range | allocs/op range |
|---:|---:|---:|---:|
| 100 | 341,059–365,509 | 190,240–190,258 | 214 |
| 1,000 | 3,972,915–4,426,241 | 1,915,018–1,916,118 | 1,433–1,435 |
| 10,000 | 36,404,529–42,444,220 | 15,012,816–15,019,650 | 12,459–12,472 |
| 100,000 | 516,957,654–925,755,080 | 128,288,688–128,331,120 | 135,578–135,813 |

The 100k cases each ran one iteration per sample (-benchtime=1x); the smaller cases ran for 500ms per sub-benchmark. These are three sub-benchmark samples in one invocation, not independent process/host trials. The 100k spread is material; no p95 or SOTA statement is warranted. Peak resident memory was not measured; B/op is cumulative allocation volume, not peak heap. The earlier JSON encoder implementation was substantially more allocation-heavy. The current custom streaming digest reduced 100k allocation volume to about 128 MB and evaluator time to roughly 0.52–0.93 s in this smoke run. The source changes and exact commands should be preserved when reproducing this comparison.
