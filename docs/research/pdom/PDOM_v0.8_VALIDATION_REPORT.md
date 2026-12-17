# PDOM v0.8 local validation report

**Date:** 17 December 2026  
**Scope:** local Python structural/integrity, synthetic telemetry/event-quality, deterministic receipt replay and change-impact conformance. No physical experiments were run.

## Test results

| Suite | Tests | Result |
|---|---:|---|
| v0.5 evidence bundle audit | 29 | 29 passed |
| v0.6/v0.8 trace adapter, event quality, schema and integration | 44 | 44 passed |
| v0.7 change-impact evaluator and schemas | 30 | 30 passed |
| Combined | 103 | 103 passed |

Python bytecode compilation passed. The synthetic v0.8 bundle contains 17 declared artifacts; all 17 file digests and required references verified. The auditor checked two source-quality mappings and replayed both normalized receipts from their exact raw trace and profile bytes. The v0.1 legacy bundle reports two events as quality not assessed.

Two new adversarial tests recalculate the normalized receipt artifact hash after modifying (1) a converted numeric value and (2) a controller identity value. Deterministic replay blocks both.

## Synthetic local microbenchmark

Environment: Python 3.13.5, Linux x86_64, glibc 2.41. Repeated local test only; not an SOTA, production-throughput or capacity comparison.

| Workload | Repetitions | Median | p95 (nearest rank) |
|---|---:|---:|---:|
| Normalize synthetic A trace (761 bytes) | 500 | 0.0829 ms | 0.1688 ms |
| Normalize synthetic B trace (623 bytes) | 500 | 0.0795 ms | 0.1795 ms |
| Audit + replay 17-artifact synthetic bundle | 50 | 2.6301 ms | 3.3646 ms |

## Limitations

- All controller data is invented synthetic data; it is not a Plasmatreat/Surfx export, OPC UA or MTConnect conformance record, or physical machine trace.
- Replay uses the same local adapter implementation that generated the receipt. It detects projection tampering relative to exact source/profile inputs, but is not an independent validation of mapping or physical-unit semantics.
- The adapter implementation itself is not authenticated or pinned to a separately trusted signature. SHA-256 detects byte changes relative to a digest; it does not prove authorship or authority.
- Source quality mapped to good remains a source-declared label, not proof of sensor health or truthful controller status.
- The evidence auditor does not authenticate calibration certificates, prove metrological traceability, determine measurement fitness, validate scientific methods, or qualify safety or process efficacy.
- The change-impact prototype depends on a declared dependency model; missing edges can create false-unaffected outputs. Unknown change paths block.

No Rust workspace compilation, Clippy, GitHub Actions pass or physical testing is claimed.