# Aero-commons Programme Architecture — v0.1

**Status:** Research and integration proposal  
**Date:** 2026-12-20  
**Owner:** Luminous Dynamics  
**Primary implementation home (initial):** `Luminous-Dynamics/symthaea`  
**Scope:** Civil and humanitarian aircraft engineering, manufacturing, fabrication, maintenance, lifecycle evidence, and open engineering infrastructure.

> This programme document is an integration architecture and work plan. It is not an aircraft design approval, engineering substantiation, maintenance instruction, production approval, or authorization to operate an aircraft.

## 1. Executive thesis

Aero-commons should not attempt to replace mature aircraft CAD, CFD, finite-element, multidisciplinary optimization, manufacturing execution, quality, or maintenance systems. Its differentiator should be an open, composable, evidence-centric lifecycle infrastructure that joins them without erasing their individual responsibilities.

The core object is not a monolithic digital twin. It is a **configuration-bound lifecycle evidence graph** connecting:

`requirements → hazards → architecture → models → analyses → design definition → manufacturing plan → process records → inspection → as-built configuration → installation → operation → maintenance → repair → return to service → retirement`

Each node is versioned and attributed. Each edge declares the relationship and its limits. Every claim names the exact aircraft, part, batch, software, model, operating context, time interval, and evidence on which it depends.

The intended paradigm shift is to make the complete lifecycle inspectable and reproducible by design, including for small operators, independent engineering groups, repair organisations, and distributed manufacturers.

## 2. Principles and non-negotiable boundaries

1. **Safety before optimization.** Safety, airworthiness, structural integrity, and regulatory constraints are hard constraints, never weighted preferences in a scalar objective.
2. **No self-certification.** A design optimizer, simulation, AI agent, supplier, or manufacturer cannot independently authorize its own result.
3. **Evidence is not authority.** Mycelix identity, governance, and provenance can establish who asserted or signed a record and under which authority. They do not make the claim physically true.
4. **Simulation is not measurement.** A simulated result remains a model result until validated against suitable physical evidence, with uncertainty and applicability declared.
5. **Unknown is not pass.** Missing, stale, contradictory, unauthenticated, out-of-domain, or configuration-mismatched evidence must remain non-pass or incomplete.
6. **Configuration is part of the claim.** Evidence cannot be reused across materially different aircraft, parts, serials, software loads, materials, tooling, processes, or mission profiles without an explicit applicability argument.
7. **Standards before new formats.** Reuse established exchange formats and specifications; add a narrow, documented Aero-commons profile where integration semantics are missing.
8. **Human accountability remains explicit.** Qualified engineers, inspectors, maintenance personnel, accountable organisations, and aviation authorities retain their respective responsibilities.
9. **Open does not mean uncontrolled.** Open designs and process knowledge still need revision control, qualified suppliers, calibration, inspection, traceability, and change management.
10. **Claim ceilings are machine-readable.** A result must say whether it supports research, simulation, bench, hardware-in-loop, ground test, flight test, or regulatory approval. Lower-level evidence does not silently promote itself.

## 3. Paradigm shifts to pursue

### 3.1 From a digital twin to an evidence graph

A digital twin can provide a useful current estimate of a physical asset, but it can also conceal model assumptions, stale data, or a mismatch between design intent and the as-built article. Aero-commons should make the dependencies explicit.

A claim record should minimally identify:

- claim ID, type, wording, and status;
- aircraft / system / assembly / part / serial / batch identity;
- design and installed-configuration digests;
- model, solver, version, settings, and applicability domain;
- input dataset, measurement device, calibration, timestamp, and provenance;
- uncertainty, exclusions, and known limitations;
- verifier identity, method, independence declaration, and authority;
- supersession, expiry, and revalidation triggers.

The graph should preserve competing claims and disagreement. It must not collapse different evidence types into one confidence score.

### 3.2 From design-for-manufacture to design-for-lifecycle

Every proposed part should be evaluated for function and for how it will be made, inspected, installed, accessed, repaired, replaced, and retired.

Design reviews should consider:
- process capability and material availability;
- geometric and tolerance feasibility;
- inspection access and measurable acceptance characteristics;
- special-process qualification and operator competency;
- tooling, fixtures, setup, and calibration needs;
- repair limits and approved repair data;
- disassembly, recyclability, and safe end-of-life handling.

Manufacturing constraints become explicit design inputs, not a late production surprise.

### 3.3 From predictive maintenance to evidence-bounded health management

Maintenance analytics should progress through distinct claim levels:

1. deterministic usage and life-limit accounting;
2. trend and anomaly indication;
3. validated fault diagnosis;
4. calibrated remaining-useful-life estimates;
5. approved maintenance decision support.

Each level requires a separate validation dataset, operating domain, uncertainty statement, and human approval process. A trend detector is not an RUL model; an RUL model is not an approved maintenance interval.

Fleet learning should preserve operator and supplier privacy and avoid leaking proprietary or safety-sensitive data across participants. Federated updates must still be audited for data quality, cohort bias, common-mode failure, and model drift.

### 3.4 From tool integration to reproducible engineering campaigns

A design result should be reproducible from a manifest that captures:
- source geometry and model revisions;
- solver/container/toolchain versions;
- mesh generation and quality reports;
- boundary conditions and material properties;
- solver settings, convergence history, and residuals;
- uncertainty and sensitivity calculations;
- output artifacts and cryptographic digests;
- independent check and validation evidence.

The workflow should be runnable locally first and scalable to CI/HPC later. A queued or skipped job is never a passing result.

### 3.5 From proprietary silos to standards-based commons infrastructure

Aero-commons should support adapters for established formats instead of inventing replacements. The initial interoperability targets are STEP AP242, QIF / ISO 23952, S1000D, ATA Spec 2000 / iSpec 2200, and documented open engineering tool interfaces.

Aero-commons profiles should specify the minimum semantics required for a safe handoff, including identity, units, configuration, revision, provenance, and evidence state.

### 3.6 From centralized production dependence to qualified distributed capability

Explore modular interfaces, repairable assemblies, locally producible non-critical parts, shared tooling designs, common quality records, and distributed maintenance capabilities. Do not presume that a design is safe to manufacture locally because its CAD files are open. Material substitution, process changes, special processes, and supplier changes require controlled qualification and approval.

### 3.7 From AI authority to AI-assisted engineering

Symthaea may propose designs, rank experiments, explain anomalies, identify missing evidence, and suggest maintenance actions. It must not grant its own authority, change controlled configurations, bypass a quality gate, or release an aircraft.

Every AI-generated proposal should carry source context, uncertainty, model version, and a human review route. An AI recommendation is not engineering approval.

## 4. Existing Luminous systems: reuse and integration map

| System | Existing relevant capability | Aero-commons responsibility |
|---|---|---|
| **Symthaea** | Helicopter and multirotor simulation/assurance; runtime safety supervision; power and source capability adapters; maintenance trends and limits; return-to-service gate; incident reconstruction; fleet anomaly detection; claim ledger | Aircraft systems reasoning, evidence orchestration, assurance and validated analytics |
| **Symthaea fabrication kernel** | CSG geometry, mesh import/export and validation, slicing, manufacturing twins, design loop, structural-analysis primitives, manufacturing process feedback | Aerospace manufacturing adapters, process qualification records, part/batch traceability and inspection links |
| **Mycelix** | Identity and credentials, commons/property, governance, attribution, supply-chain and fabrication hApp architecture | Authority, provenance, supplier/part records, shared ownership and governed collaboration |
| **Symtropy** | Common vehicle state with domain-specific physics; aircraft lift/drag envelopes, thrust, stall/control authority, weather, energy reserve and landing requirements | Scenario simulation, environmental context, mission operations and system-level trade studies |
| **Sol-Atlas** | Spatial/geographic infrastructure opportunity | Facility, airfield, test-site, inspection-location, logistics and environmental context |
| **Mycelix Praxis** | Competency and vocational-learning infrastructure | Training, skill records and competency pathways; not a substitute for aviation licences or approved training |

### Existing implementation anchors inspected

The detailed source-informed ownership split and proposed adapter contracts are in [AERO_COMMONS_EXISTING_SYSTEM_INTEGRATION_V0_1.md](AERO_COMMONS_EXISTING_SYSTEM_INTEGRATION_V0_1.md). That document distinguishes implemented source capabilities from future adapters and records known limitations; it is the working integration map, not a certification claim.

- `crates/domains/symthaea-helicopter/docs/ASSURANCE_EXTENSION_86_93.md`: digital-twin divergence, electrical power distribution, link-loss supervision, maintenance trends, fleet anomaly detection, incident reconstruction, assurance deltas, and staged fleet rollout.
- `crates/domains/symthaea-helicopter/src/return_to_service.rs`: work-order closure, task evidence, independent inspection, component installation traceability, required tests, configuration/calibration digests, release authority and release evidence.
- `crates/domains/symthaea-helicopter/src/maintenance_trend.rs`: evidence-bounded trend monitoring; sparse, stale, noisy, or unauthenticated observations remain incomplete.
- `crates/domains/symthaea-helicopter/src/maintenance_prognostics.rs`: serial-bound deterministic hours/cycles/starts/damage accounting; it does not claim validated RUL.
- `docs/architecture/MANUFACTURING_INTEGRATION.md`: fabrication kernel, Mycelix Fabrication hApp, and Supply Chain integration architecture.
- `tools/airroad-source-capability-oracle/`: read-only, identity-bound join between electrical demand and an upstream state-conditioned source capability profile.
- `docs/research/AIRROAD_MIMO_FINITE_SAMPLE_FRF_001_V0_1.md`: exact-rational excitation-rank and alias-admissibility reference, with explicit limits on physical identification claims.
- Symtropy `docs/tech/VEHICLE_SPACECRAFT_PHYSICS_AND_OPERATIONS_RUNTIME_V0_1.md`: shared operational model with distinct aircraft physics profiles.

These are source-code and specification anchors, not evidence that a physical aircraft has been designed, built, tested, certified, or approved. Mycelix's own repository maturity notes also identify substantial pre-alpha and integration-test limitations; all integration work must verify actual build and deployment state rather than assume it.

## 5. Target architecture

### 5.1 Bounded responsibility split

- **Aero-commons contract layer:** canonical identifiers, interchange profiles, lifecycle graph semantics, manifests, claim types, evidence states, versioning and adapter contracts.
- **Symthaea:** proposes and evaluates engineering hypotheses; runs assurance logic and bounded analytics; never owns external approval.
- **Symtropy:** provides scenario and system-level simulation with declared fidelity and physical assumptions.
- **Fabrication kernel:** geometry-to-process utilities and bounded manufacturing twins; never substitutes for qualified process capability or inspection.
- **Mycelix:** records identity, authority, provenance, access, governance, attestations and shared-resource agreements.
- **Sol-Atlas:** binds facilities, sites, environmental context and logistics to spatial records.
- **Independent verification:** separate analyses, qualified inspection, calibrated measurements, physical tests, external reviews and authority decisions.

### 5.2 Lifecycle state machine

A proposed part or system moves through explicit states:

`Concept → RequirementsBaselined → DesignInWork → DesignVerified → ManufacturingPlanned → ManufacturingInProcess → InspectionPending → AcceptedAsBuilt → Installed → Operational → MaintenanceDue / Quarantined → RepairInProcess → ReturnToServiceReview → ReleasedByAuthorizedParty → Retired`

States are not user-interface labels alone. Each transition needs defined entry criteria, required evidence, responsible role, and a failure disposition. A missing record cannot be treated as an implicit transition.

### 5.3 Canonical identity hierarchy

At minimum, support stable identifiers for:

- programme, aircraft type, aircraft instance, and configuration;
- system, subsystem, assembly, part definition, part instance, and serial;
- material specification, material batch/lot, supplier, and certificate;
- process plan, operation, machine/tool, fixture, operator, and calibration;
- inspection plan, characteristic, measurement, nonconformance, and disposition;
- software/firmware item, build, deployment, and configuration;
- mission/flight, operating interval, event, work order, task, repair, and return-to-service record;
- claim, evidence artifact, verifier, authority, and supersession record.

Never reuse a part-definition identifier as the identity of a physical serialised part.

### 5.4 Evidence states

Keep at least these states distinct:

- `Supported`: all declared requirements for the requested claim level are present and verified.
- `Incomplete`: required evidence is missing, stale, mismatched, or not yet verified.
- `Contradicted`: credible evidence conflicts with the claim.
- `Rejected`: the evidence or result failed a declared criterion.
- `Refused`: the request exceeds the claim's declared authority or fidelity ceiling.
- `Superseded`: a newer controlled revision replaces the artifact or claim.

Do not compress these states into a boolean or a single confidence number.

## 6. Workstreams

### AERO-01 — Lifecycle contract and evidence graph
Deliver canonical identifiers, schemas, claim/evidence types, lifecycle transitions, dependency invalidation, and signed manifest interfaces.

### AERO-02 — Engineering toolchain and multidisciplinary design
Integrate OpenVSP, VSPAERO, SU2, OpenMDAO, FreeCAD/CalculiX and other justified tools through reproducible adapters. Prioritise interoperability and verification over rewriting solvers.

### AERO-03 — Aero-structures and materials
Establish materials allowables provenance, structural loads, static/dynamic/thermal analyses, fatigue/damage accounting, composite and bonded-joint records, and coupon-to-component traceability. Treat material/process allowables as controlled, sourced data.

### AERO-04 — Propulsion, electrical and thermal systems
Extend AIRROAD's exact-configuration electrical demand/capability chain; connect propulsion, storage, power electronics, cooling and mission profiles. Physical battery and motor capability must come from validated test/model sources, not static nameplate assumptions.

### AERO-05 — Fabrication and quality
Extend the existing fabrication kernel and manufacturing integration with process plans, special-process controls, material genealogy, machine/tool calibration, in-process inspection, nonconformance, corrective action, and as-built acceptance.

### AERO-06 — MRO and continued airworthiness
Connect configuration-bound component history, work packages, findings, parts requests, task sign-offs, independent inspections, maintenance instructions, usage/life limits, reliability events, approved repairs, and return-to-service evidence.

### AERO-07 — Spatial facilities and supply network
Connect Sol-Atlas with airfields, test facilities, hangars, suppliers, material lots, transport routes, environmental exposure, and maintenance capacity.

### AERO-08 — Engineering assurance and benchmark programme
Build public, deterministic benchmark fixtures and a versioned validation ladder. Separate unit tests, analytical solutions, solver comparisons, experimental validation, HIL, ground tests, flight tests, and regulatory evidence.

### AERO-09 — Skills and commons governance
Map work roles to competency evidence and training paths; create transparent contribution, ownership, access, and stewardship rules without representing a course completion as a regulatory licence.

## 7. Programme sequence

### Phase 0 — Inventory and contracts (start immediately)
- Freeze the existing system map and link each capability to its actual source and maturity.
- Establish canonical aircraft/part/configuration/evidence identifiers.
- Document ownership and non-overlap between Symthaea, Symtropy, Mycelix, Sol-Atlas and fabrication.
- Add a standards/version register with licensing and access constraints.
- Create benchmark manifests and synthetic negative controls.

### Phase 1 — First end-to-end digital thread
- Start with one reference aircraft configuration and a small set of systems and serialised components.
- Demonstrate one design artifact, a model report, a material lot, process record, inspection result, installed configuration, operating record, work order, and return-to-service review.
- Use synthetic fixtures initially; label them synthetic in every artifact.
- Make evidence invalidation and configuration mismatch tests mandatory.

### Phase 2 — Open tool adapters and reproducible engineering
- Establish OpenVSP geometry import/export and VSPAERO baselines.
- Establish SU2 CFD benchmark cases and convergence manifests.
- Establish OpenMDAO orchestration for low-/medium-/high-fidelity design loops.
- Establish a structural solver adapter and analytical verification fixtures.
- Establish STEP AP242 and QIF round-trip conformance tests.

### Phase 3 — Manufacturing and MRO integration
- Connect material, process, quality, inspection, calibration and as-built records.
- Implement work package and maintenance record adapters aligned with aviation exchange specifications.
- Link findings and repairs to aircraft configuration and part genealogy.
- Validate return-to-service gate semantics with adversarial test fixtures.

### Phase 4 — Independent and physical validation
- Obtain qualified review of methods, requirements, hazard analyses and test plans.
- Use calibrated laboratory rigs, coupons, non-flight test articles, and approved test facilities as appropriate.
- Only make physical and operational claims supported by the corresponding controlled test and authority evidence.

## 8. Explicit non-goals for v0.1

- No new aircraft type design or flight-worthy build is claimed.
- No autonomous authority to approve a design, manufacture a safety-critical part, defer maintenance, or release an aircraft.
- No substitution for approved data, licensed personnel, production approvals, repair-station approvals, or regulator decisions.
- No claim that a reduced-order simulation is a CFD/FEA result.
- No remaining-useful-life claim without a separately validated prognostic model and applicable data.
- No assumption that additive manufacturing, a 3D-printable geometry, or an open licence makes a part suitable for flight.
- No weakening of existing safety gates to obtain green CI or demo results.

## 9. Immediate next engineering artifacts

1. `AERO_COMMONS_BENCHMARKS_V0_1.md` — benchmark matrix, target metrics, reference datasets, baselines and pass semantics.
2. `AERO_COMMONS_EVIDENCE_CONTRACT_V0_1.md` and `schemas/aero-commons/evidence-record-0.1.schema.json` — canonical lifecycle identity/evidence schema and transition rules.
3. `AERO_COMMONS_REFERENCE_BASELINES_2026Q4.md` — current public toolchain, DPW8 case distinctions, data/licensing caveats and standards applicability references.
4. `AERO_COMMONS_EXISTING_SYSTEM_INTEGRATION_V0_1.md` — inspected implementation anchors, ownership boundaries and adapter acceptance rules.
5. `AERO_COMMONS_COMPONENT_LIFECYCLE_DEMO_V0_1.md` — executable, explicitly synthetic component design-to-maintenance evidence demonstration.
6. Tool adapters with immutable manifests and no hidden solver defaults.
7. A cross-project inventory that records file/path, commit, tests, maturity, and claim ceiling rather than repeating marketing-level summaries.

## 10. Initial decision

Use the existing Symthaea repository as the first integration and research home because it already contains the helicopter assurance modules, AIRROAD adapters, manufacturing kernel, and manufacturing integration architecture. Keep Symtropy, Mycelix, and Sol-Atlas as separately owned systems connected by explicit contracts. Do not create duplicate sub-systems or migrate unrelated code just to centralise it.

The long-term programme may warrant a dedicated Aero-commons repository once the contract boundaries and ownership split have been exercised. This v0.1 work intentionally does not assume that a new repository is required.
