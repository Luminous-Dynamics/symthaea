# Aero-commons Synthetic Component Lifecycle Demonstration — v0.1

**Status:** executable synthetic software demonstration; no physical component or aircraft evidence.  
**Date:** 2026-12-20  
**Generator:** `tools/aero-commons-evidence/src/lib.rs`  
**CLI:** `--write-demo DIRECTORY`  
**Related:** `AERO_COMMONS_EXISTING_SYSTEM_INTEGRATION_V0_1.md`

## 1. Purpose

The first complete Aero-commons demonstrator is not a CFD result or a flightworthy aircraft. It is a portable evidence bundle that follows one synthetic component from design definition to an internally closed maintenance-evidence review.

It demonstrates whether the Aero-commons contract can:
- preserve typed identities between a design definition, material specification, material lot and serialised part;
- bind manufacturing execution to the exact design, lot and process-plan payload digests;
- bind measurements to exact calibration and design identities;
- represent an independent inspection as a separate attributed record;
- connect part acceptance to aircraft configuration, installation position and serial;
- link maintenance events, closed work orders, tests and configuration identity;
- validate every record and referenced artifact from an offline bundle;
- detect artifact-byte tampering and dependency graph corruption.

It does **not** represent a real aircraft, part, supplier, material certificate, qualified process, calibration certificate, inspection, maintenance event, functional test, return-to-service release or approval.

## 2. How to generate it

From the Symthaea repository root, with Rust 1.94 or newer:

```bash
cargo test --manifest-path tools/aero-commons-evidence/Cargo.toml

cargo run --manifest-path tools/aero-commons-evidence/Cargo.toml -- \
  --schema schemas/aero-commons/evidence-record-0.1.schema.json \
  --write-demo /tmp/aero-commons-component-lifecycle-demo
```

The output path must not already exist. The generator refuses to overwrite an existing directory. It writes a bundle and audits it immediately. The commands are authored but not executed in this environment because Cargo/rustc are not installed here.

## 3. Generated lifecycle

| Step | Synthetic record | Identity / dependency |
|---:|---|---|
| 1 | Aircraft configuration baseline | Synthetic aircraft type and controlled configuration digest |
| 2 | Component design baseline | Part definition and revision A |
| 3 | Material specification | Material code and specification revision, linked to design |
| 4 | Material lot receipt | Supplier ID + lot ID, linked to material spec |
| 5 | Manufacturing process plan | Process revision, linked to design and material spec |
| 6 | Measurement-device calibration | Instrument ID, calibration window and traceability context |
| 7 | Manufacturing execution | Part number + serial, linked to design, material lot and process plan |
| 8 | Dimensional measurement | Serialised item, characteristic, value, unit, uncertainty and calibration |
| 9 | Independent inspection | Distinct technician and inspector IDs, linked to execution and measurement |
| 10 | Part-acceptance claim | Material genealogy, manufacturing, measurement and inspection |
| 11 | Aircraft installation | Aircraft configuration, installation position, part revision and serial |
| 12 | Maintenance-task event | Work order, completed task and separate inspector |
| 13 | Work-order closeout | Closed work order, task closure, installation and calibration |
| 14 | Post-maintenance functional test | Test record, work-order identity, installed configuration and calibration |
| 15 | Return-to-service evidence review | Research-level completeness claim over the declared synthetic graph |

Each record has one or more JSON evidence artifacts. The artifacts are stored at:

```text
artifacts/sha256/<lowercase-sha256>
```

Each record artifact includes:
- artifact schema and artifact identity;
- owning record ID;
- evidence-kind declaration;
- a synthetic flag and research-only claim ceiling;
- explicit statement that it is not a physical measurement or approval;
- domain-specific illustrative values.

## 4. Integrity and dependency construction

For every synthetic artifact:
1. Serialize the artifact payload.
2. Compute SHA-256 over its exact stored bytes.
3. Store the artifact under the digest path.
4. Record exact URI, byte size, media type and digest in the owning record.

For every lifecycle record:
1. Add exact dependency record IDs and their canonical payload digests.
2. Remove the top-level `integrity` object from the record payload.
3. Canonicalize the remaining JSON using RFC 8785.
4. Prefix `AERO-COMMONS-EVIDENCE-V0.1` and one NUL byte.
5. Compute SHA-256 over the domain-separated bytes.
6. Insert the detached `payload_digest` into the integrity envelope.

The bundle auditor then checks:
- every record's Draft 2020-12 schema and semantic rules;
- exact record IDs and dependency edges;
- dependency payload digest equality;
- verified status and supported upstream claims where required;
- duplicate record/edge rejection and cycle detection;
- artifact URI-to-digest identity;
- artifact regular-file status (symlinks refused);
- bundle-root containment;
- exact artifact byte size and SHA-256.

An offline bundle can therefore be copied to another system and audited without dereferencing mutable network URLs.

## 5. Deliberate synthetic status semantics

In this demo, `verification.state=verified` means only that the synthetic record's structure, declared artifact bytes and graph relationships pass the software's test contract. It does **not** mean that:
- a qualified person performed the work;
- an instrument is traceably calibrated;
- a material certificate is valid;
- a process is aerospace-qualified;
- an inspection is independent in a real organisation;
- a physical dimension or test result is true;
- the component is approved for installation;
- an aircraft is airworthy;
- an authorised maintenance organisation has issued a release.

The final evidence claim remains at `claim_level=research`. Its authority scope explicitly excludes maintenance-release and regulatory authority. There is no external-approval record. The v0.1 validator independently refuses any `SUPPORTED` claim above research level and refuses all external-approval records until cryptographic signature, signer trust, delegation/revocation and regulatory-authority resolution are implemented.

## 6. Required adversarial mutations

The demonstrator should be extended with frozen mutations and expected dispositions:

| Mutation | Expected result |
|---|---|
| Replace the material lot ID on manufacturing execution | Dependency/genealogy mismatch; not supported |
| Change part revision from A to B without changing linked design record | Configuration/revision mismatch; not supported |
| Substitute part number where serial is required | Typed identity mismatch; not supported |
| Remove dimensional measurement artifact bytes | Artifact unavailable; not supported |
| Change one artifact byte but retain digest | SHA-256 mismatch; not supported |
| Expire or change the calibration validity window | Measurement evidence incomplete for the evaluation time |
| Change installer position to an undeclared position | Configuration mismatch; not supported |
| Set technician ID equal to independent inspector ID | Independence violation; not supported |
| Reopen or remove work-order closeout | Work order incomplete; not supported |
| Change a required test from pass to fail | Functional test failed; not supported |
| Change a parent record payload without updating dependent digest | Dependency digest mismatch; downstream claims not supported |
| Create a dependency cycle | Bundle rejected |
| Remove the final test record from the bundle | Missing dependency; bundle rejected |

For every mutation, retain the original bundle, the mutated bundle, exact input digests, validator version and machine-readable report. Never mutate the original fixture in place.

## 7. What this proves — and what it does not

A successful execution would demonstrate that the software can generate, package and re-audit a synthetic component lifecycle graph and detect the declared classes of evidence/artifact mutation.

It would **not** demonstrate:
- aircraft design validity;
- structural or aerodynamic performance;
- manufacturing process capability;
- metrology traceability;
- reliability or safety probability;
- maintenance organisation competence;
- compliance with Part 21, Part 43, Part 145, CS-23 or another aviation regime;
- return-to-service, airworthiness or certification.

Before describing even the software demonstration as passed, execute the documented Rust tests and CLI on the exact branch commit, capture stdout/stderr, and preserve the bundle manifest and hashes.
