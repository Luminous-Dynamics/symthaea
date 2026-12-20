# Aero-commons Evidence Contract — v0.1

**Status:** Proposed language-neutral contract for review  
**Date:** 2026-12-20  
**Related:** `AERO_COMMONS_PROGRAMME_V0_1.md`, `AERO_COMMONS_BENCHMARKS_V0_1.md`

> This contract records evidence and claims. It does not determine physical truth, create engineering authority, replace approved data, or establish airworthiness.

## 1. Purpose

Aero-commons needs one small, stable contract that all participating systems can exchange without surrendering their internal data models.

Symthaea, Symtropy, the fabrication kernel, Mycelix, Sol-Atlas, external CAD/CAE tools, metrology systems and MRO systems should keep owning their specialized records. The contract provides common identity, provenance, authority, configuration, evidence status, dependencies, integrity and lifecycle semantics.

It is deliberately an **envelope**, not a universal aircraft database and not a replacement for STEP, QIF, S1000D, ATA Spec 2000, or native engineering formats.

## 2. Contract invariants

1. Record identifiers are immutable and never reused.
2. Design definitions, physical instances, serialised items, batches/lots and installed positions are different identities.
3. Every engineering claim is bound to exact configurations, model/data revisions and operating applicability.
4. Every artifact reference includes a cryptographic content digest; a URL or filename is not identity.
5. Provenance, authority, verification and physical truth are separate concepts.
6. Missing, stale, contradictory, out-of-domain, unauthenticated or mismatched evidence never defaults to supported.
7. A dependency change can invalidate all downstream claims that relied on it.
8. Corrections create new records that supersede old records. They do not erase history.
9. A verifier's independence is an explicit, reviewable relationship, not a boolean supplied by the verifier.
10. No record or signature alone creates a regulatory approval or maintenance release unless the relevant authority, scope, and approval artifact are independently established.

## 3. Canonical entity identities

Every record subject uses a typed identity:

| Entity kind | Meaning | Example key |
|---|---|---|
| `aircraft_type` | Controlled type/design definition | `AC-TYPE-...` |
| `aircraft_instance` | Physical aircraft | `AC-REG-...` |
| `configuration` | Exact controlled configuration tree | digest + revision |
| `system` / `subsystem` | Functional decomposition element | controlled ID |
| `assembly_definition` | Reusable assembly definition | controlled part ID |
| `part_definition` | Reusable design definition | part number + revision |
| `part_instance` | Physical item | manufacturer + serial |
| `material_specification` | Controlled material requirement | spec ID + revision |
| `material_batch` | Physical material lot/batch | supplier + lot |
| `process_plan` | Controlled process route | process ID + revision |
| `process_execution` | Actual manufacturing operation | execution ID |
| `machine_tool` | Machine, tool, fixture, or gauge | equipment ID |
| `calibration` | Calibration record for equipment | record ID + effective time |
| `inspection_plan` | Controlled inspection requirements | plan ID + revision |
| `measurement` | Actual observed value | measurement ID |
| `work_order` | Maintenance or manufacturing work package | work-order ID |
| `maintenance_event` | Maintenance action or finding | event ID |
| `software_item` | Firmware/software definition | package + revision |
| `deployment` | Installed software/configuration | deployment digest |
| `facility` | Hangar, workshop, airfield, or test site | facility ID |
| `claim` / `evidence_artifact` | Assurance assertion or supporting item | immutable record ID |

Do not infer a physical serial from a part number. Do not use a type-level configuration as proof of the as-installed configuration.

## 4. Record envelope

The following is the proposed common envelope. Domain-specific payload schemas are versioned separately.

```json
{
  "schema": "aero-commons/evidence/0.1",
  "record_id": "urn:uuid:018f...",
  "record_kind": "analysis_result",
  "created_at": "2026-12-20T00:00:00Z",
  "issuer": {
    "actor_id": "did:example:engineering-team",
    "organisation_id": "org:example",
    "role": "engineering_author"
  },
  "subject": {
    "entity_kind": "aircraft_instance",
    "entity_id": "AC-RESEARCH-001",
    "configuration_digest": "sha256:...",
    "installed_configuration_digest": "sha256:..."
  },
  "assertion": {
    "claim_id": "urn:uuid:018f...",
    "statement": "The declared analysis completed for the stated model and operating point.",
    "status": "incomplete",
    "claim_level": "software_in_loop",
    "applicability": {
      "geometry_digest": "sha256:...",
      "mass_configuration_digest": "sha256:...",
      "operating_domain": "declared-domain-id",
      "exclusions": ["unvalidated off-design conditions"]
    }
  },
  "artifacts": [
    {
      "artifact_id": "urn:uuid:018f...",
      "media_type": "application/json",
      "uri": "artifact://content-addressed/...",
      "content_digest": {
        "algorithm": "sha-256",
        "value": "..."
      },
      "size_bytes": 1234
    }
  ],
  "dependencies": [
    {
      "record_id": "urn:uuid:018f...",
      "required_digest": "sha256:...",
      "relationship": "uses_input"
    }
  ],
  "provenance": {
    "source_system": "symtropy",
    "source_revision": "git:...",
    "tool_name": "solver-name",
    "tool_version": "x.y.z",
    "environment_digest": "sha256:...",
    "input_manifest_digest": "sha256:..."
  },
  "verification": {
    "state": "not_verified",
    "method": null,
    "verifier_actor_id": null,
    "independence_record_id": null,
    "review_artifact_id": null
  },
  "authority": {
    "authority_type": "internal_engineering",
    "authority_id": "org:example",
    "scope": "research-analysis-only",
    "delegation_record_id": null
  },
  "validity": {
    "valid_from": "2026-12-20T00:00:00Z",
    "valid_until": null,
    "review_due": null,
    "invalidation_triggers": [
      "geometry_revision_changed",
      "material_model_changed",
      "solver_or_settings_changed",
      "configuration_mismatch"
    ]
  },
  "relationships": {
    "supersedes": [],
    "derived_from": [],
    "contradicts": [],
    "related_records": []
  },
  "integrity": {
    "canonicalization": "RFC8785",
    "payload_digest": {
      "algorithm": "sha-256",
      "value": "..."
    },
    "signatures": []
  },
  "extensions": {}
}
```

The example is illustrative. The identifier values and digests are placeholders, and the sample analysis is intentionally `incomplete`.

### 4.1 Required fields

Every record requires:
- schema identifier and version;
- immutable record ID and record kind;
- creation time;
- issuer identity and role;
- typed subject identity;
- artifact content digests where artifacts are attached;
- provenance for generated or transformed artifacts;
- explicit status appropriate to record kind;
- relationships to superseded records and material dependencies;
- integrity metadata.

A draft may lack verification or external authority, but it must say so explicitly. Missing values do not imply successful verification.

### 4.2 Artifact storage and hashing

- Hash file bytes independently of the record payload.
- Construct the signed payload by removing the complete top-level `integrity` member from the record. Canonicalize the remaining object with RFC 8785.
- Compute `payload_digest` as SHA-256 over `UTF-8("AERO-COMMONS-EVIDENCE-V0.1") || 0x00 || canonical_payload_bytes`.
- Sign those same domain-separated payload bytes. The digest and signature list are stored in `integrity`, but the `integrity` member is never included in the payload being hashed or signed; this avoids self-reference.
- Verify the stored digest against the reconstructed payload before checking signatures. Verify each signature against the exact domain-separated payload bytes and a key whose scope, validity, delegation and revocation state are independently resolved.
- Use a maintained cryptographic implementation; do not implement signature or hashing primitives ad hoc.
- A URI locates bytes; the digest verifies that the bytes match the referenced artifact.
- Support offline export of complete manifests and artifacts for audit and long-term retention.
- Treat filename, timestamp, repository path, and mutable URL as metadata, not content identity.
- Keep key ownership, revocation, delegation and trust roots external to a raw hash.

RFC 8785 canonical JSON is applied to the payload view (the record with `integrity` removed), not to a self-containing envelope digest. Domain-specific binary artifacts retain their original byte-level digests. The exact canonical payload and domain prefix are versioned contract inputs.

## 5. Status semantics

### 5.1 Evidence state

| State | Meaning | Permitted interpretation |
|---|---|---|
| `draft` | Authoring is incomplete | No reliance |
| `submitted` | Evidence has been supplied | Awaiting review/validation |
| `verified` | Declared verification method passed | Supports only the stated evidence scope |
| `incomplete` | Required evidence is absent, stale or mismatched | Must not pass |
| `contradicted` | Credible evidence conflicts with this record | Resolve conflict before relying |
| `rejected` | Declared acceptance criterion failed | Must not pass |
| `superseded` | A controlled later record replaces it | Historical only |
| `revoked` | Issuer/authority has withdrawn the record | Must not pass |

A `verified` measurement does not automatically verify the engineering claim that consumes it. Each claim has its own acceptance and applicability rules.

### 5.2 Claim level

The contract supports explicit levels:
- `research`
- `software_in_loop`
- `bench_test`
- `hardware_in_loop`
- `ground_test`
- `flight_test`
- `regulatory_approval`

These are **not automatic promotion steps**. A flight-test record does not automatically imply regulatory approval. A regulatory approval record must cite the actual authority, approval instrument, jurisdiction, scope, configuration, conditions, and effective dates.

**Implemented v0.1 validator ceiling:** the current Rust reference validator accepts `SUPPORTED` only when `claim_level=research`, with verified evidence artifacts, matching payload digest and closed dependencies. It refuses higher-level `SUPPORTED` claims because cryptographic signer verification, authority/delegation resolution and domain-specific independent verification have not yet been implemented. It also refuses every `external_approval` record. The schema can represent higher claim levels for forward compatibility, but structural validity does not mean the v0.1 validator will accept them.

### 5.3 Disposition

Domain evaluators should return:
- `supported`
- `incomplete`
- `contradicted`
- `rejected`
- `refused`

They must also return machine-readable issue codes and evidence references. Never return only a boolean.

## 6. Provenance, authority and verification

These fields must remain separate.

### Provenance

Answers: where did this record and artifact come from?

Examples: source repository and commit, solver/build, instrument serial, calibration record, operator, data collection campaign, supplier lot, source file digest, transformation chain.

### Authority

Answers: who is authorized to issue or approve this specific record for this specific scope?

An identity credential can establish an actor's identity; a role or delegation record can establish a declared scope. Neither establishes the physical validity of the work.

### Verification

Answers: what checks were performed, by whom, with what method, against what acceptance criteria?

Verification must identify the method and exact evidence. An independent verifier must disclose shared inputs, models, software, organisations, suppliers, measurements and other common dependencies that could defeat independence.

### External approval

A regulator, approved design organisation, approved production organisation, approved maintenance organisation, or other competent body may issue an external approval record. It must preserve the original approval artifact and its scope. Aero-commons records the reference and integrity of the approval; it does not manufacture the approval.

## 7. Dependency and invalidation model

Claims declare exact dependencies. A dependency's `required_digest` is the canonical payload digest of the referenced record, encoded as `sha256:<64 lowercase hexadecimal characters>`. It is not an artifact-byte digest and does not include the referenced record's `integrity` member.

A dependency edge has:
- target record ID;
- required content digest;
- relationship (for example `uses_input`, `verifies`, `measures`, `manufactured_from`, `installed_at`, `supersedes`);
- applicability scope;
- whether the dependency is mandatory.

A downstream claim becomes `incomplete` or `superseded` when a mandatory dependency:
- changes digest or controlled revision;
- is revoked, rejected, or superseded;
- is outside its time or operating applicability;
- has a configuration or identity mismatch;
- loses a required calibration, qualification, authority, or approval;
- is contradicted by newly accepted evidence.

The evaluator must identify affected records and why they were invalidated. Do not silently update a historical claim to point at new inputs.

### 7.1 Bundle closure semantics in the first validator

The initial Rust validator requires every `verification.state=verified` record to carry at least one evidence artifact and a matching payload digest. The bundle evaluator applies dependency closure to every record with `verification.state=verified`, every `supported` assertion, and every `external_approval` record. Each referenced record must:
- exist in the supplied bundle;
- have a canonical payload digest equal to the edge's `required_digest`;
- have `verification.state=verified`;
- have `assertion.status=supported` when the referenced record itself carries a claim assertion.

Duplicate edges, duplicate record IDs, missing records, mismatched digests, unverified upstream records, and dependency cycles are non-pass. Bundle success means only that the supplied records satisfy these declared software checks; it does not establish that the supplied bundle is complete relative to the aircraft's true configuration, full technical baseline, all physical dependencies, or regulatory dossier.

## 8. Measurement and technical-data requirements

A measurement record should include:
- measured characteristic and measurand definition;
- value and machine-readable unit;
- uncertainty and method of calculation;
- instrument identity and calibration record;
- timestamp and environmental context;
- operator identity and qualification reference where applicable;
- specimen/part identity and configuration;
- sampling plan and acceptance limits;
- raw-data artifact digest and transformed-result digest.

Use a declared unit vocabulary and explicit coordinate frames. Never assume millimetres, inches, degrees, body axes, geodetic axes, or sign conventions from field names alone.

A model or solver record should include:
- governing model and fidelity;
- source revision and solver build;
- mesh/geometry and material digests;
- boundary conditions and reference frames;
- numerical settings and convergence report;
- sensitivity/uncertainty report;
- comparison/validation dataset and applicability domain;
- exact output artifact digests.

## 9. Lifecycle event types

The first event vocabulary should include:

**Engineering:** `requirement_baselined`, `hazard_opened`, `design_revision_created`, `analysis_completed`, `design_reviewed`, `configuration_released`.

**Manufacturing:** `material_received`, `material_quarantined`, `process_started`, `process_completed`, `inspection_completed`, `nonconformance_opened`, `disposition_approved`, `part_accepted_as_built`.

**Installation and operations:** `part_installed`, `software_deployed`, `mission_started`, `mission_completed`, `limit_exceedance_recorded`, `incident_recorded`.

**Maintenance:** `finding_recorded`, `work_order_opened`, `task_completed`, `component_removed`, `component_installed`, `repair_completed`, `independent_inspection_completed`, `return_to_service_reviewed`, `maintenance_release_recorded`, `part_retired`.

Each event is append-only. Events can be corrected or superseded but not silently rewritten. Event order uses both recorded time and, where available, trusted occurrence time; clock uncertainty and offline reconciliation must be explicit.

## 10. Integration mapping

| System | May issue | Must not independently assert |
|---|---|---|
| Symthaea | analysis results, anomaly findings, evidence-gap findings, model-based recommendations | physical validity, authority, airworthiness or release |
| Symtropy | simulation/scenario results and model manifests | physical validation or regulatory approval |
| Fabrication kernel | geometry/process simulation and mesh/quality reports | special-process qualification or part acceptance without qualified inspection |
| Mycelix | identity, delegation, provenance, governance and attestations | physical truth or technical correctness by consensus |
| Sol-Atlas | spatial records and facility/context relationships | engineering fitness or facility authorization without evidence |
| External CAE/metrology/MRO tools | native outputs and signed records | authority beyond the issuer's actual scope |

## 11. Mandatory negative-control suite

The first reference implementation must reject or mark incomplete at least these fixtures:

1. part number used where a physical serial is required;
2. material batch does not match the installed part's genealogy;
3. design revision changes but analysis claim remains marked supported;
4. calibration is expired at the measurement time;
5. a measurement lacks a unit or reference frame;
6. a required special process has no qualification reference;
7. an inspector is the same person as the technician where independence is required;
8. a work order is open or a required task is deferred;
9. an installed part is not in the expected configuration;
10. a model result is presented as a physical test;
11. a flight-test claim is promoted to regulatory approval without an approval artifact;
12. signature verifies a different envelope digest;
13. an authority credential is expired or outside delegated scope;
14. a supplier/process/material revision changes after the as-built acceptance;
15. a stale technical instruction is used for the maintenance task;
16. an offline event is reconciled with an invalid or ambiguous order;
17. a common measurement source is misrepresented as independent verification;
18. an artifact URL resolves to bytes with a different digest.

The evaluator must preserve the reason for non-pass, not merely reject the record.

## 12. Implementation sequence

1. Freeze this envelope and the identity/status vocabularies after review.
2. Write JSON Schema and Rust types from the reviewed contract.
3. Add canonicalization and content-hash test vectors.
4. Add signature verification using maintained cryptographic libraries.
5. Add typed lifecycle payloads for configuration, manufacturing, inspection and maintenance.
6. Add dependency invalidation and append-only supersession semantics.
7. Add adapters for existing Symthaea records and Mycelix attestations.
8. Add STEP/QIF/ATA/S1000D references without copying or distorting their native semantics.
9. Add end-to-end fixtures across at least one part and one maintenance work order.
10. Require external technical review before using the contract in a production, maintenance-release or certification context.

## 13. Acceptance criteria for v0.1 implementation

- Schema validates positive fixtures and rejects malformed envelopes.
- Canonicalization produces stable known-answer digests.
- Any mutation to a signed artifact or envelope is detected.
- A typed design definition cannot be confused with a physical serialised item.
- Every mandatory dependency resolves to an immutable record and matching digest.
- Stale, revoked, superseded, contradicted and configuration-mismatched dependencies block support.
- Authority and provenance cannot be inferred from a signature alone.
- A record with insufficient authority or claim level is refused, not silently downgraded or upgraded.
- Historical records remain available after correction and supersession.
- Offline export contains enough data to verify the manifest without relying on a live server.

## 14. Open decisions before code freeze

- Canonical identifier syntax and tenancy/namespace allocation.
- JSON versus CBOR for compact signed records; JSON remains the initial human-readable reference.
- Exact signature envelope and key-rotation/revocation profile.
- Unit vocabulary and coordinate-frame vocabulary.
- Event ordering for offline/federated sites with imperfect clocks.
- Retention, privacy, access-control and export policy for proprietary or personal data.
- How to preserve original paid/controlled standards while exposing only open metadata and mappings.

These decisions should be recorded explicitly. They must not be hidden as implementation defaults.
