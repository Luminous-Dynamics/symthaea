# PDOM v0.9 governed change-impact validation

**Date:** 17 December 2026  
**Status:** local synthetic test and graph-scale validation; no actual organizational approval or requalification.

## Executed results

| Check | Result |
|---|---:|
| Governed change-impact behavioural tests | 25/25 passed |
| Graph-scale and metamorphic tests | 5/5 passed |
| JSON Schema Draft 2020-12 and fixture tests | 5/5 passed |
| **v0.9 suite total** | **35/35 passed** |
| Combined PDOM v0.5–v0.9 Python suites | **138/138 passed** |
| Python bytecode compilation | Passed |
| Source-event byte digest check | Passed |
| Normalized projection digest check | Passed |

The synthetic 17-artifact v0.8 bundle also passed the evidence-integrity audit with all 17 artifacts verified. This remains an integrity pass only.

## Graph microbenchmark

Environment: Python 3.13.5, Linux 6.18.64 x86_64, glibc 2.41. Warm-up excluded, one machine, synthetic single-chain graph.

| Nodes | Repeats | Median | p95 nearest-rank | Invalidated |
|---:|---:|---:|---:|---:|
| 1,000 | 9 | 4.963 ms | 45.137 ms | 1,000 |
| 5,000 | 9 | 27.348 ms | 70.251 ms | 5,000 |
| 10,000 | 9 | 56.095 ms | 104.122 ms | 10,000 |
| 50,000 | 7 | 446.890 ms | 555.611 ms | 50,000 |

These are local Python implementation measurements, not SOTA or production capacity results. Tail variance remains high.

## Correctness and residual risk

- Material-lot change invalidates surface evidence; PAW is marked unchanged only relative to the declared model and is not requalified.
- Unknown source-property paths block all claim-impact conclusions.
- Reviewer quorum, roles, model/approval digest pins and review deadlines are checked.
- Reviewer identities, authorities and signature references are not cryptographically authenticated.
- A wrong but well-formed and pinned dependency model can still produce a false-unaffected result. This is intentionally demonstrated by a negative test.
- Source change-event bytes and normalized projection bytes have separate digests, with a source event reference and source-supplied digest preserved.

No physical experiment, vendor integration, scientific qualification, metrological traceability, safety decision or production release was performed.
