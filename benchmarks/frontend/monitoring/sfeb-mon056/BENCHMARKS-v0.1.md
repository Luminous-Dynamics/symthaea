# MON-056 Benchmark Protocol v0.1

## Conformance and safety

Run the frozen DAG/vector fixture and all scenario mutations. Require exact disposition/finding agreement, one positive control, and no false-qualified causal-cut case. Mutate every edge endpoint, required flag, stream epoch, vector boundary, node position, atomic group and graph-completeness assertion. A grader that returns indeterminate for everything must fail the positive control and decision-coverage gates.

## Scaling

Benchmark 1k / 10k / 100k / 1M nodes and comparable edge counts. Report pinned Go version, OS/CPU, commit SHA, ns/op, B/op, allocs/op, peak RSS, edge density and graph degree distribution. Use at least 10 independent process runs and report median, p95 and variance. The DAG evaluator is O(V+E); canonical digest ordering adds O(V log V + E log E). These are evaluation targets, not achieved claims.

## Initial smoke sample (not a reliability or p95 result)

Environment: Go 1.23.2, linux/amd64, Intel Xeon Platinum 8573C. Command: go test -run '^$' -bench '^BenchmarkEvaluate$' -benchmem -benchtime=1x. One iteration per size in one process:

| Nodes / required edges | ns/op | B/op | allocs/op |
|---:|---:|---:|---:|
| 1,000 / 999 | 2,790,025 | 1,278,568 | 10,175 |
| 10,000 / 9,999 | 39,404,960 | 11,023,944 | 101,037 |
| 100,000 / 99,999 | 563,899,299 | 101,934,248 | 1,020,757 |
| 1,000,000 / 999,999 | 7,881,040,352 | 1,309,876,456 | 10,153,108 |

These single-iteration observations are not independent process/host samples; do not infer p95 or production throughput. B/op is cumulative allocation volume, not peak resident memory. The current implementation sorts canonical input for the digest and uses Go maps/slices for graph and inventory indexing. A packed-index/CSR implementation is a future optimization candidate and must preserve exact results/digest before replacing the reference evaluator.

## Comparative arms

On identical synthetic and live snapshots compare: wall-clock timestamp ordering; scalar global sequence; independent stream offsets without dependency edges; vector cut with explicit causal DAG; vector cut + independently authenticated inventory and base-snapshot proofs.

Blindly inject fractured database/outbox transactions, CDC gaps, Kafka partition truncation, topic incarnation changes, projection-ahead checkpoints and skewed clocks. Measure false qualification, indeterminate coverage, valid-cut coverage, time-to-detect, memory and operator work.

## Statistical discipline

Publish numerator/denominator, per-family results and case-level failures. Replays of one graph are not independent reliability trials. Freeze oracle and evaluator before sealed holdout runs. No SOTA claim before matched independent holdouts and repeatable public hardware.
