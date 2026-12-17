# Symthaea Cognitive Substrate: Existing Interface Audit v0.1

**Date:** 2026-12-16  
**Source revision:** `main` / Mamba-RS base `80f077175754d66a45a5ad8f106b7a762d7d7409`  
**Status:** Repository source inspection; not a claim of runtime integration or test completion.

## Executive finding

The most important correction to the initial Cognitive Substrate proposal is that Symthaea already has a promising, typed, modality-neutral communication/evidence layer in `crates/core/symthaea-communication/src/lib.rs`.

This makes the highest-value next step **integration and lifecycle completion**, not a second universal semantic schema.

The existing crate defines observation, temporal segmentation, grounding, evidence, provenance, confidence, and capability types. The memory systems and Broca can be connected through these types and a durable memory-event layer.

## 1. Existing types and useful properties

### `SignalObservation`
Current fields include:
- content-derived `id`, with `computed_id()`, `validate_identity()`, and `refresh_id()`;
- modality;
- raw samples and derived features;
- original and normalized text;
- uncertain spans and a `TimeSpan`;
- optional location and sensor calibration;
- source identity and environment metadata.

This is a strong multimodal observation object. It is not yet a general durable memory lifecycle: `TimeSpan` is expressed as seconds, and the current observation has no explicit record-time/valid-time distinction or retention lifecycle. Determine whether a wrapper or additive fields are needed before extending the base type.

### `EventFrame` and `GroundedConceptGraph`
- `EventFrame` has a predicate, role map, and attribute map.
- `GroundedConceptGraph` contains nodes and edges.
- `ConceptNode` stores kind, label, grounding references, and confidence.
- `ConceptEdge` stores source, relation, target, evidence IDs, and confidence.

These types provide a clear shared semantic interface for grounded events and relationships. Their current string-valued attributes are easy to serialize but insufficient for robust typed quantities, units, temporal intervals, probability distributions, and typed qualifiers without additional schema.

### `MeaningHypothesis`
The current representation includes:
- ID and source communication-unit IDs;
- referent and intent;
- optional event frame;
- composition and counter-hypotheses;
- supporting and contradicting evidence;
- confidence.

This is particularly valuable: it already allows multiple competing interpretations and explicit support/contradiction links. It should be evaluated as the basis for cognitive claims/beliefs before introducing a parallel Claim struct.

### Evidence and provenance
- `Provenance` records provider, provider version, model hash, feature flags, and transformations.
- `EvidenceRecord` distinguishes observational correlation, held-out prediction, permutation control, intervention, and independent replication.
- `CommunicationEvidence` records dataset/model hashes, lineage, split hashes, preregistration, replication status, calibration, experimental status, and domain.
- `CommunicationResult<T>` binds a value to capability, confidence, alternatives, provenance, and evidence.

The result validator checks that confidence is finite and in [0,1], capability does not exceed the declared stage ceiling, provider and model hash are present, and evidence is non-empty. In applicable domains it also requires preregistered intervention evidence before promoting higher capability.

These are useful epistemic and scientific-integrity primitives. However:
- confidence in a result is not necessarily calibrated probability;
- provider provenance is not a substitute for provenance of the original real-world source;
- capability levels (Signal, Unit, Structure, Reference, Intent, Dialogue) are not truth states;
- the result wrapper is not a durable event store;
- the evidence types need mapping to ordinary end-user claims and persistent memory.

## 2. Recommended ownership boundaries

| Responsibility | Canonical owner to start with | Gap to resolve |
|---|---|---|
| Raw multimodal observations | `SignalObservation` | Global timestamp, clock uncertainty, retention and source authentication policy |
| Segmentation and temporal anchors | `CommunicationUnit`, `TimeSpan` | Cross-session clock semantics and durable ordering |
| Grounded event/proposition form | `EventFrame` | Typed quantities/qualifiers and validity interval |
| Entity and relation composition | `GroundedConceptGraph` | Schema versioning and contradiction/supersession semantics |
| Candidate meanings/beliefs | `MeaningHypothesis` | Explicit lifecycle, temporal validity, calibrated uncertainty |
| Derivation lineage | `Provenance` | Original source lineage and event provenance |
| Experimental/benchmark evidence | `EvidenceRecord`, `CommunicationEvidence` | Runtime evidence receipts for action and factual claims |
| Pipeline result envelope | `CommunicationResult<T>` | Durable event identity and memory commit/retraction protocol |
| Cross-session memory | `symthaea-memory` | Adapters and write/read integration with canonical communication types |
| Language realization | Broca | Independent proposition-level verification and claim-to-text trace |

## 2.1 Confirmed integration seam

The memory and communication layers were not joined at the crate boundary at the audited base revision. The current research branch adds a one-way dependency and an additive wrapper/store prototype; the following bullets describe the original gap and the integration work still outstanding:

- At the audited base revision, `crates/domains/symthaea-memory/Cargo.toml` did not declare `symthaea-communication`. The research branch now adds the dependency.
- At the audited base revision, the inspected memory source files did not directly use `SignalObservation`, `MeaningHypothesis`, or `CommunicationResult`. The new prototype uses `SignalObservation` and `MeaningHypothesis`; full active-path adapters remain outstanding.
- `SemanticEntry` stores an HDC vector, a cognitive-cycle timestamp, optional category, prediction error, and encoding confidence. It does not store a typed proposition, evidence IDs, source lineage, or valid-time interval.
- `ConversationTurn` stores turn number, role, content, Φ, and a UTC creation timestamp. It does not directly bind the turn to a communication observation or grounded event.
- `CausalLearning` records an action, outcome, a before/after Φ value, a pattern, and a timestamp; it does not carry an evidence or verification receipt reference.
- `GraduationEvent` carries an HDC content vector, label, source, survival/activation signals, and a single `is_verified` boolean. That boolean is too coarse to replace a typed verification receipt with verifier identity, scope, checks, evidence, and outcome.

This is the first high-value seam. The goal is not to discard these working memory mechanisms. It is to make their durable records point to typed, evidence-carrying communication objects and to preserve the memory-specific lifecycle.

### Minimal adapter direction

1. Add a versioned memory-event record or reference that points to existing communication object IDs and records session/episode association, record time, valid time, and lifecycle status.
2. Preserve HDC vector indexes as derived retrieval indexes. Store the stable source/object ID beside each index entry.
3. Replace boolean-only verification semantics at the memory boundary with a reference to a typed VerificationReceipt or equivalent existing evidence result. Keep any compatibility boolean as a derived view, never the authoritative record.
4. Use SQLite transactions to commit the memory-event reference and associated index metadata consistently.
5. Add a fixture migration test before changing persisted schemas.

## 2.2 Additive prototype now on the research branch

The branch now contains an initial implementation of the memory-lifecycle boundary:

- crates/domains/symthaea-memory/src/cognitive_record.rs defines EvidenceLinkedMemoryRecord, reusing SignalObservation and MeaningHypothesis while adding record/valid time, session/episode references, provenance, evidence references, schema versions, and lifecycle events.
- MemoryLifecycleEvent represents retain, contest, conflict resolution, supersession, retraction, and expiry as separate serialized events. replay_lifecycle validates append order and terminal-state rules.
- crates/domains/symthaea-memory/src/cognitive_store.rs provides a namespaced SQLite store with immutable record insertion, transactional lifecycle append, ordered replay, bitemporal `records_valid_at(valid_at, known_at)` queries, and explicit erasure.
- The v2 store persists source/evidence and lifecycle-reference edges in normalized tables. Record insertion and lifecycle append reject missing references and references recorded after their dependent claim/decision. A compound index supports recorded-time/valid-time filtering.
- Explicit erasure computes the transitive dependent-record closure: derived records and lifecycle targets that cite the erased record are also deleted, along with their lifecycle events. This avoids leaving stale derived content with dangling provenance after a privacy erasure.
- A v1-to-v2 migration rebuilds normalized links from serialized records/events, normalizes legacy contest events by adding their conflicting record to the event evidence list, and replays every migrated lifecycle history before advancing the schema. Orphan references, chronological violations, or invalid transitions fail the migration.
- The store uses its own tables and schema metadata. It does not rewrite the existing conversation-memory schema.

**Qualification boundary:** the code and unit tests are authored in the draft PR, but no Rust compiler or test runner was available during this work. This is not a compile/test pass. The active SemanticMemory, ConversationMemory, HippocampusActor, and MemoryCoordinator paths are not yet migrated to use this store.

### What remains before integration

1. Compile and run the new crate tests at the exact branch head.
2. Run the new v1-to-v2 migration and transitive-erasure fixtures on the exact branch head; add durable fixture artifacts and compatibility tests.
3. Decide whether evidence IDs should resolve to persisted communication records or to a separate typed evidence-artifact store; the current prototype resolves IDs to persisted memory records.
4. Add adapters from the current semantic/episodic/conversation records.
5. Run an end-to-end fact-update/contradiction/abstention fixture using the same answer generator across memory arms.

## 3. Architecture implication

Use three layers rather than a monolithic new schema:

1. **Communication/grounding layer:** existing observation, unit, event, graph, hypothesis, evidence, and provenance structures.
2. **Memory lifecycle layer:** append-only event references, recorded/valid time, session/episode association, expiry, supersession, retraction, and reversible consolidation.
3. **Cognitive orchestration layer:** retrieval, task-specific computation routing, prediction, planning, verification, and authorization.

This keeps exact evidence and typed meaning separate from approximate neural indexes. HDC can index SignalObservation-derived or EventFrame-derived representations, but the retrieved vector must resolve back to the source record and its provenance.

## 4. Highest-value integration experiment

Before designing a new generic Claim type, implement a fixture adapter that:

1. creates a content-addressed `SignalObservation`;
2. derives a `CommunicationUnit` and grounded `EventFrame`;
3. constructs a `MeaningHypothesis` with support and contradiction links;
4. persists references and lifecycle metadata through the current memory layer;
5. retrieves the belief by lexical, HDC, and graph routes;
6. updates it after a new contradictory observation;
7. answers with exact source and valid-time references;
8. verifies that a retracted/superseded claim is not presented as current.

This experiment tests the architectural seam directly and avoids an expensive model training dependency.

## 5. Open questions before runtime changes

- Are the communication types used by memory and Broca today, or are there parallel DTOs and implicit conversions?
- Which fields are stable API, and which are experimental?
- Are source IDs stable across ingestion transformations?
- What timebase does each `TimeSpan` use, and can it safely cross sessions/devices?
- Can `MeaningHypothesis` represent a currently accepted belief separately from an unresolved candidate?
- How should confidence calibration be attached to an individual proposition?
- Are evidence requirements appropriate for ordinary memory records as well as research pipeline outputs?
- How are supersession, retraction, expiry, and privacy deletion represented and tested?

Do not begin a large migration until these questions are answered by call-site and serialization inspection.

## 6. Decision

**Adopt `symthaea-communication` as the first candidate for the canonical semantic/evidence contract. Do not create a competing universal Observation/Claim/Graph schema in v0.1.**

Add only the minimal memory-lifecycle and time/provenance fields demonstrated to be missing. Keep the change additive, versioned, and fixture-tested.
