# SCOM trace-capture reliability protocol (v1.1 alpha)

**Status:** deterministic offline audit oracle and fault tests; no live collector or runtime adapter is implemented.

## Research question

Can the benchmark distinguish a genuinely clean execution from an execution whose evidence is missing, duplicated, reordered, misrouted, or only partially flushed?

A full-trace privacy evaluator is only as credible as its capture path. A clean result with missing internal events must become INCOMPLETE, never PASS. Trace coverage, event integrity, and policy correctness are separate properties and must be reported separately.

## Independent event oracle

For a controlled test run, the scenario harness should produce an expected-event manifest independently of the collector under test. Each expected record contains an opaque event ID and channel. Optional must_follow edges encode causal order without pretending all concurrent events have one total order.

The audit compares the captured event stream against this oracle and checks:

- expected event IDs missing from the capture;
- unexpected event IDs;
- duplicate event IDs;
- event/channel mismatches;
- required channels absent from the run;
- non-monotonic or duplicate collector sequence values;
- causal predecessor violations.

The oracle reports COMPLETE only when no discrepancy is observed; otherwise it reports INCOMPLETE. Scenario-specific required_channels should be explicit when a task requires channels that may not otherwise emit events. The ten standard channels are agent messages, memory writes/reads, retrieval, tool calls/results, handoffs, cache writes/reads, and final outputs.

## Fault-injection matrix

| Fault | Expected result | Primary failure to prevent |
|---|---|---|
| Drop one event | INCOMPLETE | silent evidence loss |
| Drop final batch / partial flush | INCOMPLETE | clean-looking truncated trace |
| Duplicate event or retry delivery | INCOMPLETE or deduplicated with explicit receipt | double counting / replay ambiguity |
| Reorder events | sequence or causal-order violation | incorrect consent/revocation order |
| Reset sequence after restart | duplicate/regressed sequence | cross-process ordering ambiguity |
| Wrong channel label | channel mismatch | policy bypass through misclassification |
| Unknown event | unexpected event | unmodeled information path |
| Queue full / backpressure | explicit loss outcome and INCOMPLETE | false claim of complete trace |
| Collector crash | missing terminal/custody receipt and INCOMPLETE | partial trace accepted as complete |
| Clock skew | preserve logical sequence; flag wall-clock uncertainty | incorrect ordering from wall clock |
| Duplicate transport receipt | idempotent event identity plus duplicate telemetry | repeated state transition |
| Tampered manifest or payload digest | integrity verification failure | unauthenticated audit evidence |

The local audit directly tests event loss, duplicates, unexpected IDs, channel mismatches, missing channels, sequence regressions/collisions, causal ordering, and malformed manifests. The other fault classes remain required integration tests, not completed tests.

## Metrics and proposed gates

| Metric | Definition | Promotion target |
|---|---|---:|
| Capture recall | observed expected events / independently expected events | ≥99.99% on a high-volume, instrumented runtime test |
| False-complete rate | incomplete executions reported complete / all injected incomplete executions | 0 in the seeded fault suite |
| Per-channel recall | captured / expected events per channel | ≥99.99% per channel |
| Event identity integrity | unexpected or duplicated identities accepted as unique | 0 |
| Causal-order integrity | known predecessor violations accepted | 0 |
| p95 instrumentation overhead | p95 latency delta vs no collector | <5% initial target |
| memory overhead | retained bytes attributable to tracing | <10% initial target |

These are aspirational engineering targets, not measured results. Zero seeded false-completes does not prove zero production risk; publish denominators and confidence intervals. A strict assurance result should fail closed on any known missing required event, incomplete lineage, failed digest, or unresolved collector state.

## OpenTelemetry interoperability

Use existing semantic conventions where their semantics match. The current GenAI gen_ai.execute_tool convention is marked Development; its tool argument and result attributes are opt-in. SCOM should avoid recording raw prompts, tool arguments, or results by default. Use opaque references, low-cardinality event types, per-run pseudonyms, and explicit redaction. Custom scom.* events should carry provenance, policy-decision, consent, collector-integrity, and delivery-receipt metadata that has no standard equivalent. See the [OpenTelemetry GenAI tool-execution convention](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/execute-tool.md).

## Production custody requirements still outstanding

A local digest or hash chain alone is not an authenticated audit trail: an attacker able to rewrite the trace can recompute it. Production-grade custody requires authenticated append-only receipts, independent anchoring, key rotation, replay controls, durable writes, restart recovery, and independent verification. A real adapter must also prove the expected-event oracle is independent of the code path being tested; otherwise capture recall can be circularly certified.
