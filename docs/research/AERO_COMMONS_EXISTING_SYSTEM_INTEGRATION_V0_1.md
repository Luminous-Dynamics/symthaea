# Aero-commons Existing-System Integration Map — v0.1

**Status:** source-informed integration design, not an assertion that the adapters below already exist.  
**Date:** 2026-12-20  
**Parent:** `AERO_COMMONS_PROGRAMME_V0_1.md`  
**Contract:** `AERO_COMMONS_EVIDENCE_CONTRACT_V0_1.md`  
**Benchmarks:** `AERO_COMMONS_BENCHMARKS_V0_1.md`

## 1. Core decision

Aero-commons should be a **federated lifecycle evidence and interoperability layer**, not a new aircraft CAD system, CFD solver, maintenance system, supply-chain ledger, or digital-twin platform.

The systems already own useful domain capabilities. They should continue to own their native types, physics, policies, and evidence ceilings. Aero-commons should define the shared envelope, canonical identity references, dependency relationships, content-addressed artifact packaging, standards profiles, and cross-system replay/audit entry points.

This is a compositional architecture:

`domain system → native result/evidence → Aero-commons adapter → immutable lifecycle graph → independent review`

No consensus, signature, hash, simulation, or AI-generated analysis establishes physical truth by itself.

## 2. Existing implementation anchors inspected

| System | Actual repository anchor | Existing responsibility | Integration decision |
|---|---|---|---|
| Symthaea helicopter assurance | `crates/domains/symthaea-helicopter/src/return_to_service.rs` | Maintenance task/work-order assessment, independent inspection, component serials, traceability, life-limit reset evidence, required tests, freshness, deployment/calibration digests, release authority/evidence | Adapt native report and input IDs; do not reimplement its maintenance gate inside Aero-commons |
| Helicopter assurance bundle | `crates/domains/symthaea-helicopter/src/qualification_evidence_bundle.rs` | Required artifact-kind coverage, duplicate/conflicting artifact identities, digest-format checks, authenticity references | Map it as a native bundle assessment; improve the native non-cryptographic FNV summary only through a separately reviewed migration, never relabel it as SHA-256 |
| Helicopter assurance roadmap | `crates/domains/symthaea-helicopter/docs/ASSURANCE_EXTENSION_94_101.md` | Hazard closure, freedom from interference, trusted identity/time, rollback drills, endurance campaigns, fleet safety actions, return-to-service, certification dossier | Preserve `ReadyForExternalReview` as a claim ceiling, not a certificate |
| Fabrication kernel geometry | `crates/domains/symthaea-fabrication-kernel/src/provenance.rs`, `mesh.rs`, `validate.rs`, `export.rs` | Geometry fingerprints, bounded mesh checks, STEP subset, STL/3MF export, manufacturing-oriented geometry | Store the native geometry fingerprint and exact artifact bytes as separate evidence fields; never mistake a stable non-cryptographic fingerprint for a cryptographic digest or CAD proof |
| Fabrication kernel attestation | `crates/domains/symthaea-fabrication-kernel/src/attestation.rs`, `trust.rs` | Manifest SHA-256, signer-provided detached signatures, signature policy, time-scoped trust snapshot and key lifecycle checks | Reuse the verified native attestation/report and trust snapshot references; map signers, algorithms, validity, revocation and usage scope into the common envelope without downgrading verification |
| AIRROAD | `tools/airroad-source-capability-oracle/src/lib.rs` | Read-only join of bus demand and upstream state-conditioned source capability; exact aircraft/pack/mission/source identity and interval matching; adverse/nominal/favourable bounds | Adapter should link its exact input/output manifest digests and preserve `UnknownMissingCapability` / identity mismatch dispositions |
| AIRROAD contract | `tools/airroad-source-capability-oracle/README.md` | Explicitly excludes battery electrochemistry, voltage sag, SOC/SOH propagation, thermal runaway and multi-bus transient/shared-source models | Keep battery physics upstream. Do not claim this adapter proves battery safety, aircraft performance or certification |
| Symtropy | `Luminous-Dynamics/symtropy/docs/tech/ARCHITECTURE.md`, `crates/core/symtropy-physics/src/replay.rs` | N-dimensional rigid-body mechanics, collision/joint systems and replay snapshots; declared deterministic replay boundaries | Use for appropriate multibody, handling, ground-operation, mechanism and scenario studies. It is not a CFD or certification solver |
| Symtropy runtime | `Luminous-Dynamics/symtropy/README.md`, root `Cargo.toml` | Bevy 0.19 runtime and separate physical/AI/governance crates | Keep engine/version/tooling identity in each replay manifest; do not imply cross-platform floating-point bitwise identity |
| Mycelix supply chain | `Luminous-Dynamics/mycelix-supplychain/README.md`, `specs/examples/batch_produced.json`, `rust/service/Cargo.toml` | Alpha reference flow for production events, credentials, hash-linked lineage, product-passport bundles, CSV/MQTT and ERP/EDI adapters | Reuse the product-passport/event pattern for supplier lots and certificates after API, license and build-state review; treat repo status as alpha, not a qualified production deployment |
| Sol Atlas | `Luminous-Dynamics/sol-atlas-leptos/Cargo.toml`, `src/app.rs`, `sol-atlas-core/src/lib.rs` | Leptos/WebGL geospatial globe, shared geo/types/data primitives, static data fallback and optional Holochain-backed layers | Add a facility/site/airfield/test-location adapter when actual aviation records exist. Today this is a spatial integration opportunity, not a pre-existing aviation facility registry |
| Symthaea engineering roadmap | `docs/engineering/SYMTHAEA_ENGINEERING_ROADMAP.md` | Solver-agnostic simulation bridge, digital twin, formal safety and dry-run adapter boundaries | Prefer evolving the existing simulation/formal-safety interfaces over adding another orchestration framework |

The inventory is source-code evidence, not a build receipt. The Mycelix supply-chain README labels its reference implementation Alpha. The Symtropy architecture explicitly limits its determinism statement; bitwise equality is not promised across platforms or multithreaded runs. The fabrication kernel documents remaining CAD/process qualification limits. Those boundaries must remain visible in every adapter.

## 3. Ownership rules

### 3.1 Symthaea helicopter / aircraft assurance

Symthaea helicopter owns maintenance and aircraft assurance decisions within the scope of its implemented gate. Aero-commons should export:

- aircraft and work-order identity;
- required and observed task IDs/statuses;
- technician and inspector identities, role/qualification references and independence assessment record;
- component part number, revision, serial, installation position, removed serial and approved-configuration identity;
- required traceability and life-limit evidence;
- required test kinds, test outcomes, tolerances, timestamps and artifact digests;
- expected/observed deployment and calibration digests;
- attributable release authority and original release evidence;
- the native assessment outcome (`Released`, `Rejected`, `Incomplete`) and issue codes.

The adapter must never translate `Incomplete` into `supported`, or treat an internal `Released` result as a regulator-issued approval. Preserve the native status and the exact policy/version used to evaluate it.

### 3.2 Fabrication kernel

Fabrication kernel owns geometry operations, mesh validation, slicing/toolpath and fabrication-specific attestations.

An adapter should carry both:
1. the kernel's native geometry fingerprint / process identity; and
2. an Aero-commons SHA-256 digest of the exact exported artifact bytes.

Those identities answer different questions. A quantized mesh fingerprint helps identify a geometry under its declared policy; the byte digest identifies the precise file. Neither proves that the geometry is safe, manufacturable, dimensionally correct, or approved.

The kernel's signed fabrication manifest and time-scoped trust report should be referenced as native evidence. Never replace the kernel's trust semantics with a Boolean `signed=true`.

### 3.3 AIRROAD / electrical power

AIRROAD remains a read-only capability join. Its adapter should bind:
- aircraft configuration and as-installed battery-pack configuration;
- source/battery instance and source boundary;
- bus and exact mission-profile digest;
- exact interval IDs, time windows and operating-context/source-state digests;
- source model identity/version/output digest and evidence-manifest digests;
- adverse/nominal/favourable capability bounds and reserve result;
- native disposition and per-interval failure details.

Do not recompute battery physics inside Aero-commons. Do not interpret `FeasibleWithinSuppliedCapability` as battery safety or airworthiness. Preserve unknown/mismatch/non-pass outcomes.

### 3.4 Symtropy / scenario simulation

Symtropy should emit a simulation manifest with:
- crate and source revisions;
- integrator and constraint settings;
- exact initial conditions and ordered command/replay tape;
- fixed timestep and simulation horizon;
- environment/terrain/weather inputs;
- random seeds, thread configuration and determinism scope;
- output snapshots, event stream and content digests;
- declared model fidelity and explicit exclusions.

Use Symtropy for suitable multibody/rigid-body, mechanism, ground-support, handling and operational scenario studies. Route CFD to SU2/OpenFOAM-class tools and structural analysis to an appropriate FEM toolchain. Agreement between two simulations is not physical validation.

### 3.5 Mycelix / supplier provenance and authority

Mycelix should own identity, issuer credentials, delegation/role proofs, supplier event lineage, product-passport publication and commons governance.

Aero-commons should reference:
- credential and claim IDs;
- issuer DID and credential schema/version;
- signature/verification result and trust snapshot;
- selective-disclosure context where applicable;
- upstream event and previous-claim references;
- access/privacy classification and retention policy.

A DKG claim is evidence of an attributed assertion and its provenance, not truth by consensus. A supplier-issued certificate must still be checked against the relevant material, batch, process and receiving-inspection requirements. The observed repository currently labels its supply-chain reference implementation Alpha; pilot/production readiness must be established independently.

### 3.6 Sol Atlas / site and facility context

Sol Atlas is the geospatial context adapter, not the owner of aircraft qualification. Where real aviation-site data becomes available, link:
- controlled facility/site/airfield identifier;
- coordinate reference system and geodetic datum;
- runway/apron/hangar/test-cell geometry revision;
- environmental and operating constraints with source/time validity;
- logistics distance, infrastructure dependencies and emergency/access context;
- survey/measurement artifacts and accuracy/uncertainty.

Static map position is not a survey. A rendered map is not a site approval, obstacle survey, runway inspection or operational authorisation.

## 4. Proposed adapter contract

Every adapter should implement the following flow without owning the source subsystem's decision logic:

1. **Read native result:** obtain the exact typed input and native outcome from the owning subsystem.
2. **Freeze source identity:** record repository/source revision, schema version, tool version, policy version and environment manifest.
3. **Export original evidence:** preserve native report bytes and relevant referenced files unchanged.
4. **Hash exact bytes:** calculate SHA-256 over each exported artifact, with exact byte size and media type.
5. **Create envelope:** bind typed subject, configuration, claim level, applicability, provenance, source authority reference and native status.
6. **Map dependencies:** link exact upstream payload digests; never substitute latest-by-name or a mutable URL.
7. **Run cross-system checks:** identity consistency, dependency closure, artifact retrieval/hash, schema compatibility, claim ceilings and revocation/supersession state.
8. **Return structured disposition:** `supported`, `incomplete`, `contradicted`, `rejected` or `refused`, with issue codes and native-system references.
9. **Preserve the native result:** the adapter may not rewrite, upgrade or suppress the source system's outcome.

Aero-commons should not require a global distributed ledger for every file. Content-addressed artifacts, detached manifests, signed attestations where required, and portable offline evidence bundles should work without a live network connection.

### v0.1 validator claim ceiling

The current standalone reference validator accepts `SUPPORTED` only at `claim_level=research`, and only where the supplied artifacts, canonical payload digest and declared dependency graph pass the software checks. It refuses all higher-level `SUPPORTED` claims and refuses every `external_approval` record. This is intentional: signature verification, signer-key resolution, authority/delegation/revocation checks and domain-specific independent verification are not implemented yet.

Adapters may preserve higher-level native source results and their claim levels in the data envelope for traceability, but they must not ask the v0.1 validator to promote those claims to supported. Until the trust resolver exists, higher-level outcomes stay incomplete/refused at the common validation boundary. The validator's research-level success does not establish physical truth or independent engineering approval.

## 5. Integration sequence

| Priority | Adapter or contract | First executable proof |
|---|---|---|
| P0 | Existing native return-to-service → Aero-commons envelope | Import one synthetic helicopter RTS fixture and preserve its native `Incomplete` / `Rejected` reason codes |
| P0 | Fabrication geometry and attestation → artifact + identity envelope | Export one synthetic mesh/manifest; verify byte digest, geometry fingerprint and trust report remain distinct |
| P0 | AIRROAD source-capability report → interval evidence | Preserve exact mission/source/configuration identity and unknown/non-pass dispositions |
| P1 | Mycelix supply-chain event/credential → material lot passport | Synthetic lot → supplier credential → manufacturing execution → receiving inspection chain |
| P1 | Symtropy replay → simulation-level record | Replay the exact same pinned single-threaded command tape; document deterministic scope and compare output digest |
| P1 | Sol Atlas site reference → spatial evidence | Link one synthetic facility/test-site point and survey uncertainty without inventing real site data |
| P2 | Solver-agnostic simulation bridge adapters | OpenFOAM/SU2 and FEM request/result manifests with explicit model-fidelity and convergence evidence |
| P2 | S1000D / ATA / QIF / AP242 mapping profiles | Preserve native documents and schemas; map stable identifiers and references without flattening semantics |

## 6. Integration test matrix

Mandatory positive cases:
- exact source artifact bytes and payload digest reproduce;
- native subsystem `Incomplete` remains `Incomplete`;
- an exact approved configuration and serial link resolves;
- supplier lot, process execution, inspection and installed position form a closed lineage;
- AIRROAD interval identity and source state match the exact mission input;
- Symtropy replay is reproducible within its declared deterministic scope;
- independent inspection evidence identifies a distinct authorised inspector.

Mandatory negative controls:
- part-number/serial substitution;
- material-lot mismatch;
- calibration stale at measurement time;
- changed geometry fingerprint with unchanged claimed design revision;
- source capability for another aircraft configuration or battery pack;
- different mission interval or operating point;
- expired/revoked signer trust snapshot;
- supplier credential valid for a different product/lot;
- simulation record represented as physical test evidence;
- Sol Atlas static coordinate presented as a verified survey;
- native return-to-service `Incomplete` promoted to `Released`;
- common upstream dataset/measurement misrepresented as independent verification.

Targets: zero false `SUPPORTED` results across the frozen hard-negative suite, and report positive false rejection separately. Do not collapse the native subsystems' issue codes into a generic pass/fail boolean.

## 7. Explicit exclusions

This integration map does not claim:
- a completed or certified aircraft design;
- a qualified aerospace manufacturing process or special process;
- a physically validated CFD/FEA/propulsion model;
- a battery safety finding;
- an approved maintenance programme, maintenance release or return-to-service authorisation;
- a certified site, runway, hangar or test facility;
- Mycelix supply-chain production readiness;
- cross-platform bitwise determinism for Symtropy;
- complete STEP B-Rep/PMI, QIF conformance or S1000D/ATA standards implementation.

These are separate work items requiring domain-specific evidence, competent review and relevant authority approval.
