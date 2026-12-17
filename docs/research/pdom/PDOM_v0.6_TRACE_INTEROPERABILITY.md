# PDOM v0.6 — trace interoperability prototype

**Date:** 17 December 2026  
**Status:** synthetic prototype; no vendor-native format, production adapter, metrological validation or process qualification.

## Purpose

Two deliberately synthetic controller record structures exercise the boundary between heterogeneous equipment telemetry and PDOM evidence. They are invented fixtures, **not** Plasmatreat, Surfx, OPC UA or MTConnect records.

## Non-negotiable rules

1. Retain the exact source trace as an independent artifact and bind its SHA-256. A normalized record never replaces the raw trace.
2. Bind exact adapter-profile bytes by SHA-256.
3. Preserve controller, head, firmware/software, recipe identity and source event through explicit source paths.
4. Retain a list of all unmapped native leaf paths. Never silently drop unknown fields.
5. Keep physically different quantities separate. DC-bus input power and RF forward power are deliberately not assigned a generic shared \`power\` identity.
6. A commanded setpoint is not a measurement. Only an explicit \`reading_kind = measured\` maps to \`is_measurement = true\`.
7. Missing uncertainty remains null, not zero.
8. Keep source timestamp, clock-correction offset, synchronization receipt and offset uncertainty distinct.
9. Volumetric flow requires actual-at-meter or standard-at-reference-conditions basis. Standard flow requires reference temperature and pressure; actual flow includes a meter-location reference.
10. Conversion factors and \`conversion_ref\` are declared and hash-bound, not independently verified by this prototype.
11. The receipt's claim ceiling is \`telemetry_normalization_only_not_dose_or_qualification\`. It does not infer delivered dose or qualify a process.

## Synthetic fixture outputs

| Quantity | Synthetic A | Synthetic B |
|---|---:|---:|
| Electrical quantity | DC bus input power, 450 W | RF forward power, 455 W after kW→W mapping |
| Power uncertainty | 2 W | 3 W |
| Gas flow | 2500 mL/min = 2.5 L/min | 2.4 L/min |
| Gas-flow uncertainty | 25 mL/min = 0.025 L/min | 0.04 L/min |
| Commanded setpoint | 500 W | 0.500 kW |
| Clock offset (UTC minus source clock) | +0.125 s | −0.250 s |
| Offset uncertainty | 0.005 s | 0.010 s |

These are arithmetic and provenance fixtures, not machine readings, treatment recipes or plasma performance data.

## Evidence-bundle integration

The integrated builder creates a 17-artifact bundle: the v0.5 synthetic study/evidence package plus two raw traces, two adapter profiles and two normalized trace receipts.

The v0.5 auditor understands \`process_trace\`, \`adapter_profile\` and \`normalized_trace_receipt\`. For each normalized receipt it requires exactly one trace and one profile parent, checks that embedded digests match the parent bytes, verifies the trace reference, and refuses reading-kind or claim-ceiling promotion.

## Run

\`\`\`bash
python3 -m unittest discover -s tests -v
python3 -m unittest discover -s interop/tests -v
python3 -m compileall -q tools interop tests
python3 tools/pdom_build_interop_demo_bundle_v0_1.py fixtures/interop_bundle
python3 tools/pdom_receipt_audit_v0_1.py --index fixtures/interop_bundle/index.json --root fixtures/interop_bundle
\`\`\`

Expected local suite: 29 audit tests + 28 adapter/schema/integration tests. The combined synthetic bundle has 17 artifacts and should return \`PASS_BUNDLE_INTEGRITY_NOT_QUALIFIED\`.

## Not solved

No real vendor schema, OPC UA/MTConnect conformance, transport/security, calibration authenticity, metrological traceability, conversion-semantics authority, dose, physical performance, safety or production qualification is implemented. Before real use, require signed profiles, a reviewable conversion registry, sensor-status semantics, clock synchronization evidence, source cybersecurity review and independent cross-vendor replay.
