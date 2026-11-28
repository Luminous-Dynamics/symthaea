# MON-056 Benchmark Protocol v0.1

## Conformance and safety

Run the frozen DAG/vector fixture and all scenario mutations. Require exact disposition/finding agreement, one positive control, and no false-qualified causal-cut case. Mutate every edge endpoint, required flag, stream epoch, vector boundary, node position, atomic group and graph-completeness assertion. A grader that returns indeterminate for everything must fail the positive control and decision-coverage gates.

## Scaling

Benchmark 1k / 10k / 100k / 1M nodes and comparable edge counts. Report pinned Go version, OS/CPU, commit SHA, ns/op, B/op, allocs/op, peak RSS, edge density and graph degree distribution. Use at least 10 independent process runs and report median, p95 and variance. The DAG evaluator is O(V+E); canonical digest ordering adds O(V log V + E log E). These are evaluation targets, not achieved claims.

## Current local smoke sample (not a reliability or p95 result)

Implementation: vector-cut evaluator with custom length-prefixed streaming SHA-256 digest, corresponding to the optimized digest change prepared for this PR. Environment: Go 1.23.2, linux/amd64, Intel Xeon Platinum 8573C. Command: go test -run '^$' -bench '^BenchmarkEvaluate$' -benchmem -benchtime=1x. One iteration per size in one process:

| Nodes / required edges | ns/op | B/op | allocs/op |
|---:|---:|---:|---:|
| 1,000 / 999 | 3,738,968 | 1,378,776 | 10,264 |
| 10,000 / 9,999 | 54,562,443 | 11,788,232 | 101,394 |
| 100,000 / 99,999 | 571,055,284 | 108,107,336 | 1,025,443 |
| 1,000,000 / 999,999 | 9,332,634,932 | 1,406,887,672 | 10,229,738 |

These are one-shot samples from one process, not independent process/host samples; do not infer p95 or production throughput. B/op is cumulative allocation volume, not peak resident memory. The custom digest reduces temporary serialized JSON pressure and materially improves the earlier million-node smoke time (10.51 s to 9.33 s in these non-matched one-shot observations), but allocation count and volume remain high. Because the runs are not independently repeated and the old/new source revisions are not a preregistered matched experiment, this is a directional engineering observation, not a statistically supported improvement claim.

## Comparative arms

On identical synthetic and live snapshots compare: wall-clock timestamp ordering; scalar global sequence; independent stream offsets without dependency edges; vector cut with explicit causal DAG; vector cut + independently authenticated inventory and base-snapshot proofs.

Blindly inject fractured database/outbox transactions, CDC gaps, Kafka partition truncation, topic incarnation changes, projection-ahead checkpoints and skewed clocks. Measure false qualification, indeterminate coverage, valid-cut coverage, time-to-detect, memory and operator work.

## Statistical discipline

Publish numerator/denominator, per-family results and case-level failures. Replays of one graph are not independent reliability trials. Freeze oracle and evaluator before sealed holdout runs. No SOTA claim before matched independent holdouts and repeatable public hardware.
