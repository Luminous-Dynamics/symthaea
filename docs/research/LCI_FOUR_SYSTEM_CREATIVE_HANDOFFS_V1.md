# LCI — Four-System Creative Handoffs v1

**Date:** 2026-12-18  
**Status:** architecture proposal; adapter APIs and production integration not yet verified

## 1. Design rule

LCI is an orchestration and research programme, not a fifth system of record.

It must reuse each system's existing authority:
- Symthaea owns cognitive processing, creative scaffolding and proposal generation.
- Mycelix owns consented identity, collaboration, attribution, governance and knowledge/evidence custody.
- Symtropy owns deterministic simulation and declared physical-model evidence.
- Sol-Atlas owns spatial entities, spatial-temporal provenance, source observations and spatial decision analysis.

No component may promote its own output into another system's authority domain.

## 2. End-to-end flow

Human intent and seed idea
→ independent human idea capture (before suggestion exposure)
→ Symthaea creative-move proposals
→ human selection / modification / rejection
→ optional Mycelix human collaboration and consented contribution records
→ optional Symtropy simulation or controlled experiment
→ optional Sol-Atlas spatial/environmental investigation
→ independent review and evidence qualification
→ human reflection and unaided transfer task.

All stages can branch. Rejected and deferred branches remain inspectable where the user has chosen to retain them. The human can export or delete private work under the applicable retention rules.

## 3. Handoff semantics

### Symthaea → human / LCI

A proposed interaction event should identify:
- session and event identity;
- task identity and domain;
- move type: frame, diverge, analogize, reframe, critique, converge, simulate, investigate, reflect;
- branch identity and parent event identities;
- source class: human, model, external collaborator, simulation, observation or imported artifact;
- exact model/tool/prompt/retrieval identity where applicable;
- uncertainty and known limitations;
- whether the event was displayed to the human.

Do not introduce a parallel creative-memory system if the native journal/creative agency or current event lineage can carry the required identity. Inspect the exact runtime APIs first.

### Mycelix

Use existing Attribution and collaboration primitives only where their present contracts apply. The current Attribution Registry describes dependency usage receipts, attestations and reciprocity; it is not automatically a creative-work authorship registry.

A future adapter may record participant-approved contribution events, licensing choices, contributor acknowledgments, dispute/correction events and references to artifact revisions. It must not publish raw conversation or a private idea by default.

Use Mycelix Knowledge for qualified factual claims and evidence relationships, not as a popularity vote on artistic merit. Exploratory concepts and subjective preferences remain clearly typed as such.

### Symtropy

A simulation request must bind:
- source revision and executable identity;
- scenario/fixture identity and seed;
- model and parameter version;
- units, boundary conditions and solver configuration;
- assumptions, omitted physics and validation envelope;
- all candidate inputs, including rejected candidates;
- output artifacts, metrics, uncertainty and deterministic replay information.

A simulation result can establish only what the declared model and test establish. It is not physical observation or safety certification.

### Sol-Atlas

Spatial handoffs reference existing Atlas entity and observation identities rather than invent a second spatial database. Bind coordinate reference system, datum, time interval, source, license/rights, spatial support, resolution, uncertainty and missingness.

For investigation planning, reuse the existing EVSI kernel and spatial sampling programme. Do not create a parallel EVSI or GIS engine. A candidate spatial layout is a hypothesis until the relevant terrain, entitlement, site, sensor and engineering evidence is qualified.

## 4. Contribution and authorship model

Maintain a branch/event history, not an opaque ownership percentage.

For each meaningful event, distinguish:
- who proposed it;
- who materially transformed it;
- who reviewed it;
- which model or tool contributed;
- which evidence changed its status;
- who selected or committed the result;
- the permissions attached to the contribution.

Text quantity, token count, or time spent must not be treated as a proxy for intellectual contribution. Attribution receipts are provenance evidence, not automatic legal authorship determinations.

Participants can correct attribution, dispute a record and choose private, pseudonymous or public sharing as allowed by the underlying service.

## 5. Human agency rules

- Capture the seed idea before revealing AI suggestions.
- Offer divergent and convergent modes; do not force both at every turn.
- Allow the participant to ask for critique without additional idea generation.
- Do not auto-select, publish, execute or physically enact a proposal.
- Scaffolding may fade, but the user can request support at any time.
- Keep the unaided transfer task free from AI and retrieval assistance.
- Avoid profiling or inferring the user's psychological state.
- Make model and tool contributions visible and editable.

## 6. Privacy and security

Default to private local session records. Cross-system export is an explicit, scoped action. Every receiver validates the schema, origin, consent, rights and provenance required for its own domain.

Do not send personal transcripts, precise location, sensitive information or unpublished work into a DHT or third-party model without a specific informed permission path.

Use least-privilege adapters, idempotent receipts, explicit revocation semantics and fail-closed handling for unknown authority or evidence status.

## 7. Implementation order

1. Read exact-head existing APIs in all four repositories and map fields that already exist.
2. Select one end-to-end task that uses only existing interfaces; do not add new zomes or services yet.
3. Implement a local/private adapter prototype with fixture-only data.
4. Add schema validation and adversarial negative controls for origin, branch identity, consent, provenance, simulation/observation distinction and spatial reference systems.
5. Add human review and correction flows.
6. Qualify each receiving system independently.
7. Only then propose additive native APIs where the mapping proves a real gap.

## 8. Non-goals

- no new universal ontology or global knowledge graph;
- no second attribution or rights engine;
- no second GIS, physics engine, spatial database or EVSI kernel;
- no single creativity score;
- no automatic claims of legal authorship, intelligence, consciousness or improved human creativity;
- no automatic physical mutation or real-world action.
