# PDOM v0.8 — source event quality and telemetry validity

**Date:** 17 December 2026  
**Status:** synthetic adapter/evidence prototype; no vendor conformance or sensor-health qualification.

## Why v0.8 exists

The v0.6 adapter preserved source trace, adapter profile, equipment identity, event time, uncertainty and reading kind. It still left an important ambiguity: a numeric readback could originate from an event whose source controller marked stale, degraded, invalid or alarmed. Preserving that code as an unmapped field is not enough if downstream users may treat the numerical field as ordinary telemetry.

v0.8 introduces an explicit, profile-bound event-quality mapping.

## Contract

Each v0.2 adapter profile declares the exact source-native status path, a named mapping reference and an exact source-code-to-quality-state map.

Allowed normalized states are: good, degraded, stale, invalid, alarm and unknown. An unknown source code maps to unknown, never good. A missing quality context prevents v0.2 normalization. Every normalized reading carries the event quality state, while the receipt also binds the source code, source path, mapping reference and mapping status.

The profile bytes are hash-bound by the receipt; the evidence auditor re-reads the source trace and adapter profile, checks mapping consistency, and rejects a receipt that promotes a different source code/state or changes a reading's quality state. Non-good states block the bundle-integrity audit.

## Crucial limitation

A source status code mapped to good is still only a source-declared condition. This prototype does not authenticate the controller, prove the status signal itself is correct, inspect sensor self-diagnostics, establish calibration validity, or prove the measurement is fit for the endpoint. It checks consistency between a raw trace, a declared mapping and its normalized receipt.

The bundle disposition remains PASS_BUNDLE_INTEGRITY_NOT_QUALIFIED; it never becomes PASS_PROCESS or QUALIFIED.

## Compatibility

v0.1 receipts remain readable but report normalized_quality_events_not_assessed. They are not silently upgraded. A workflow requiring event quality must require v0.2 receipts and treat unassessed v0.1 events according to its explicit policy.

## Tests

The v0.2 suite covers good, degraded/invalid, unknown source codes, missing and malformed quality contexts, receipt state promotion, per-reading promotion, schema validation and integrated 17-artifact bundle audit. All samples are synthetic.

## Future internal work

1. Add sample-counter continuity and gap detection across sequences, not just individual events.
2. Model status/quality per signal where a controller exposes different states for power, flow and temperature.
3. Bind source alarm/event logs and clock synchronization evidence.
4. Add signature/trust policy for adapter profiles and quality-code maps.
5. Challenge the mapping with real public standards examples before implementing OPC UA or MTConnect imports.