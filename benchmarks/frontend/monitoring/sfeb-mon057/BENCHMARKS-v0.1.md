# MON-057 Benchmark Protocol v0.1

Freeze positive and negative proof bundles. Mutation families: missing roles, unknown/extra roles, required/optional substitution, duplicate proofs, claim/target/scope/cut binding mismatch, unsupported proof versions, invalid dispositions, missing digests/expiry, expired proof and lease minimization. Keep a positive valid bundle so always-block and always-indeterminate graders fail.

Report exact dispositions, per-role coverage, valid-claim coverage, false qualifications, false blocks, indeterminate rate, expiry/lease correctness, digest stability and compile cost. Test 6, 20, 100, 1k and 10k proof roles; 10 independent process runs; report p50/p95/p99, allocations, peak RSS and invalidation propagation. Targets: zero critical false qualification; exact minimum mandatory proof expiry; zero role substitution accepted; production_use_permitted always false.

No SOTA claim before matched holdouts and independent oracle mutation tests.


## Initial local smoke sample (not a p95 result)

Environment: Go 1.23.2, linux/amd64, Intel Xeon Platinum 8573C. Command: `go test -run '^$' -bench '^BenchmarkEvaluate$' -benchmem -benchtime=1x`. One iteration per role-count in a single process:

| Proof roles | ns/op | B/op | allocs/op |
|---:|---:|---:|---:|
| 6 | 145,023 | 34,624 | 408 |
| 20 | 112,431 | 44,624 | 65 |
| 100 | 306,380 | 199,168 | 168 |
| 1,000 | 3,012,560 | 1,927,640 | 1,149 |
| 10,000 | 63,832,154 | 22,813,120 | 10,788 |

The six-role first sample includes cold-start effects and the allocations differ across tiny inputs; these values are only a one-shot implementation smoke, not stable latency distributions. Run multiple independent processes on pinned hardware before making p50/p95/p99 claims. Cumulative allocation traffic is not peak RSS.
