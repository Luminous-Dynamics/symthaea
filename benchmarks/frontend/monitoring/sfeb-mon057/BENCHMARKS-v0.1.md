# MON-057 Benchmark Protocol v0.1

Freeze positive and negative proof bundles. Mutation families: missing roles, unknown/extra roles, required/optional substitution, duplicate proofs, claim/target/scope/cut binding mismatch, unsupported proof versions, invalid dispositions, missing digests/expiry, expired proof and lease minimization. Keep a positive valid bundle so always-block and always-indeterminate graders fail.

Report exact dispositions, per-role coverage, valid-claim coverage, false qualifications, false blocks, indeterminate rate, expiry/lease correctness, digest stability and compile cost. Test 6, 20, 100, 1k and 10k proof roles; 10 independent process runs; report p50/p95/p99, allocations, peak RSS and invalidation propagation. Targets: zero critical false qualification; exact minimum mandatory proof expiry; zero role substitution accepted; production_use_permitted always false.

No SOTA claim before matched holdouts and independent oracle mutation tests.
