# PDOM v0.8 — source event quality and replayable normalized traces

**Date:** 17 December 2026  
**Status:** synthetic adapter/evidence prototype; no vendor conformance, source authenticity or measurement qualification.

## Why v0.8 exists

The v0.6 adapter preserved source trace, adapter profile, equipment identity, event time, uncertainty and reading kind. The v0.8 extension binds source-declared event quality (good, degraded, stale, invalid, alarm or unknown). A further review found that matching source and profile hashes alone did not prove that the normalized values in a receipt were still the values produced from those inputs: an altered receipt could be rehashed along with its bundle index.

v0.8 therefore adds deterministic projection replay during evidence-bundle audit.

## Contract

Each v0.2 adapter profile declares the exact source-native status path, a named mapping reference and an exact source-code-to-quality-state map. Unknown source codes map to unknown, never good. Missing or malformed quality context blocks or rejects normalization. Every normalized reading carries the event quality state.

The evidence auditor requires exactly one source trace and one adapter profile in the normalized receipt lineage. It verifies source/profile digests and references, replays the correct versioned adapter from the exact source/profile bytes, and compares the complete replayed projection with the receipt. This catches modified normalized values, event identity, unit conversions, timestamps, unknown-field lists and event-quality states even when the receipt artifact hash and bundle index are recalculated.

Non-good or unknown source event quality blocks the bundle-integrity audit. A source code mapped to good remains only a source-declared state.

## Important trust boundary

Replay uses the same local adapter implementation that generated the receipt. It proves deterministic consistency with that implementation, not independent correctness of conversion semantics, sensor truth, controller authenticity, metrological traceability, method validity or process performance. The adapter code itself is not authenticated by this prototype. A production design would pin versioned adapter code through a separately trusted release/attestation mechanism and require independently reviewed conversion semantics.

The final disposition remains PASS_BUNDLE_INTEGRITY_NOT_QUALIFIED. It is never a process, measurement-fitness or product qualification.

## Compatibility

v0.1 receipts remain readable and are replayed with the v0.1 adapter, but their source event quality is explicitly reported as not assessed. Workflows that require event quality must require v0.2 receipts; they must not silently upgrade legacy evidence.

## Tests

The synthetic suite exercises source quality good, degraded, stale, invalid, alarm and unknown states; missing/malformed mappings; quality promotion; per-reading promotion; source/profile digest mismatch; and receipt tampering after recomputing the receipt artifact hash. Both a converted numeric value and a controller identity mutation must fail deterministic replay.

All controller traces are invented synthetic fixtures. They are not Plasmatreat or Surfx exports, OPC UA/MTConnect conformance examples or measurements from a physical machine.

## Next internal work

1. Add per-signal quality states where the source exposes separate quality for flow, power and temperature.
2. Add sample-counter continuity and gap detection across a trace sequence.
3. Bind source alarm/event logs and clock synchronization receipts.
4. Pin adapter implementation hashes to a separately trusted release manifest.
5. Validate interoperability against public OPC UA/MTConnect reference examples before any real vendor import.