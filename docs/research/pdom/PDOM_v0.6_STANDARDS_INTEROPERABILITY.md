# PDOM v0.6 — standards interoperability map

**Date:** 17 December 2026  
**Status:** architecture research; not a standards conformance or certification claim.

## Key paradigm shift: compose, do not replace

PDOM should not invent a competing industrial telemetry language, manufacturing object model, metrology exchange format or provenance ontology. Mature standards already cover substantial parts of this problem:

- **OPC UA** provides industrial information, messaging, communication and conformance models across sensors, controllers, MES and enterprise systems. Source: https://reference.opcfoundation.org/specs/OPC-10000-1/4/
- **MTConnect** provides semantic data models for manufacturing equipment; OPC Foundation and MTConnect have a joint OPC UA companion approach. Sources: https://opcfoundation.org/markets-collaboration/mtconnect/ and https://www.mtconnect.org/opc-ua-companion-specification/
- **ISA-95 / IEC 62264** describes enterprise/control integration, including equipment, material, personnel and manufacturing-operation objects. Source: https://reference.opcfoundation.org/specs/OPC-10030/full
- **QIF / ISO 23952:2020** provides a structured quality-information framework from design through manufacturing and inspection, including measurement plans and results. Source: https://qifstandards.org/about-qif/
- **W3C PROV-DM** models data provenance through entities, activities, agents and derivations. Source: https://www.w3.org/TR/prov-dm/
- **NIST metrological traceability policy** treats traceability as a property of a measurement result linked through a documented calibration chain, with uncertainty contributed by every link. Source: https://www.nist.gov/metrology/metrological-traceability

PDOM's role is to compose these standards into a plasma-specific, claim-bounded evidence envelope while keeping native records as primary evidence.

## Layering proposal

| Layer | Reuse | PDOM responsibility | Do not duplicate |
|---|---|---|---|
| Device telemetry/control | OPC UA; MTConnect and its OPC UA companion when supported | Preserve native data, schema/model version, identity, events and source digests; provide explicit adapter profiles | PLC, SCADA, controller logic or generic telemetry bus |
| Manufacturing operations | ISA-95 / IEC 62264 | Link an execution to equipment, material/lot, personnel roles and operation/job context | MES, ERP, inventory, work orders or personnel registry |
| Quality/metrology | QIF / ISO 23952 where applicable | Reference measurement plans, results, method revisions, part/specimen lineage and uncertainty | New generic quality-data exchange format |
| Provenance | W3C PROV-DM / PROV-O | Bind trace → normalization activity → normalized record → analysis → result → bounded claim | Competing universal provenance ontology |
| Measurement trust | VIM/GUM, calibration systems and NIST traceability policy | Link the result to measurand, instrument, calibration chain, uncertainty, method and validity interval; abstain when evidence is absent | Claim that a calibrated instrument alone proves traceability or fitness |
| Application qualification | PDOM passport, study record and process-chain graph | Bind plasma exposure, material/matrix, dose, downstream endpoint, transfer envelope, integrity, byproducts, safety and lifecycle | Universal scalar dose or a score that can trade away safety |

## Fit and limits

### OPC UA and MTConnect

These are natural starting points for production telemetry when equipment supports them. MTConnect is particularly oriented toward manufacturing equipment and machine-tool semantic data; its OPC UA companion makes that model available through OPC UA. This does not mean every plasma system implements either standard, nor does it establish scientific meaning or dose.

### ISA-95 / IEC 62264

Use existing equipment, asset, material, role and operation identifiers from manufacturing systems. PDOM should reference their identifiers and revisions, not clone inventory, staff or work-order truth into parallel registries.

### QIF / ISO 23952

Use QIF where its information model fits quality inspection and measurement workflows. Do not force plasma diagnostics, chemical species assays or exposure models into unsuitable QIF fields. If a real gap exists, document it before proposing an extension.

### W3C PROV

Model the raw trace as an Entity, normalization as an Activity, adapter profile and software/operator as provenance inputs/Agents, and the normalized receipt as a derived Entity. Continue through analysis, result and bounded claim. PROV expresses relationships; it does not prove truth or authenticity.

### Metrological traceability

A local verifier can check a referenced calibration record's instrument/measurand and stated validity interval. It cannot verify authority authenticity, a complete SI traceability chain, certificate validity, uncertainty-budget correctness or fitness for purpose. NIST explicitly states that traceability is a property of a measurement result—not merely an instrument or report—and does not guarantee fitness for purpose.

## Standards-aligned conformance tests

1. OPC UA / MTConnect import retains source namespace, NodeId/DataItem identity, timestamp, status/quality, model version and unknown extensions.
2. Commanded setpoint, measured readback, calculated value and alarm are never merged into one signal.
3. ISA-95 material, equipment, person/role and operation identifiers resolve to the same source object and revision on export/replay.
4. QIF measurement plan/result references retain method revision, characteristic, units, uncertainty and specimen/part identity.
5. W3C PROV export reconstructs source trace → adapter activity → normalized record → analysis → result → claim, without orphan/circular derivations.
6. Equipment-model, material-lot, calibration, method or adapter changes invalidate only dependent claims.
7. Import/export retains unknown extensions and the raw-source digest.
8. Test against public reference examples and synthetic controlled fixtures; do not invent vendor schemas or claim formal certification from schema validation.

## Falsifiable differentiation

Hashes and a JSON schema are not a moat. PDOM only has a defensible advantage if a frozen cross-vendor challenge set demonstrates source-field retention, correct reading-kind separation, independent replay from trace through outcome, scoped invalidation after controlled change, and lower integration/requalification cost than the customer's current OPC UA/MTConnect + ISA-95 + QIF + QMS/LIMS workflow—with no increase in false-safe acceptance.
