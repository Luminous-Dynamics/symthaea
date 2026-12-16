# Symthaea Cognitive Contracts v0.1

**Date:** 2026-12-16  
**Status:** Proposed interface contract; no Rust API or schema migration is implied.

## Purpose

Define the smallest shared semantic contract that lets heterogeneous mechanisms cooperate without collapsing all knowledge into a universal vector representation.

The first implementation should adapt existing `EventFrame`, `GroundedConceptGraph`, memory, and verification types wherever possible. This document is a semantic specification, not a request to duplicate those types.

## 1. Existing canonical structures to reuse

The current `symthaea-communication` crate already provides a substantial part of this contract. Before adding a new type, check these existing structures:

| Existing type | Current role | Reuse boundary / gap |
|---|---|---|
| `SignalObservation` | Multimodal observation with content-derived identity, modality, samples/features, uncertain spans, timing, calibration, source identity, and environment | Add absolute record/valid-time and retention semantics at the memory-event layer if required; do not duplicate an observation type |
| `CommunicationUnit` / `TimeSpan` | Time-bounded units associated with an observation | Useful for segmentation and temporal anchors; verify clock/timebase semantics before using across sessions/devices |
| `EventFrame` | Predicate, role map, and attributes | Natural basis for grounded proposition/event representation; current string-valued attributes need typed quantities, units, qualifiers, and temporal scope where necessary |
| `GroundedConceptGraph`, `ConceptNode`, `ConceptEdge` | Modality-neutral graph with grounding references and evidence-linked edges | Reuse for concepts and relations; preserve exact observation/evidence references |
| `MeaningHypothesis` | Candidate interpretation with event frame, composition, counter-hypotheses, supporting and contradicting evidence, and confidence | Strong starting point for beliefs; explicit epistemic lifecycle, validity interval, supersession, and calibrated confidence may need extension |
| `Provenance` | Provider, provider version, model hash, feature flags, transformations | Reuse for derivation lineage; distinguish model provenance from original-world source identity |
| `EvidenceRecord` / `CommunicationEvidence` | Evidence kind, result hash, preregistration, independent replication, dataset/model hashes, lineage, split hashes, calibration, and domain | Reuse for experimental and benchmark evidence; ensure the evidence model also covers ordinary claims and user-provided sources |
| `CommunicationResult<T>` | Result envelope with capability, confidence, alternatives, provenance, and evidence | Prefer this envelope over a second generic result wrapper; it does not by itself provide durable event identity, memory retention, or belief lifecycle |
| `CapabilityLevel` | Signal, Unit, Structure, Reference, Intent, Dialogue | Treat as a claim ceiling about communicative capability, not as a truth label or calibrated epistemic status |

The current `CommunicationResult::validate` checks confidence range, stage capability ceiling, provider/model provenance, and presence of evidence. For some domains, it also requires preregistered intervention evidence before higher capability levels. This is a valuable foundation, but it is not a complete long-term memory, truth-maintenance, or authorization system.

**Architectural decision:** use `symthaea-communication` as the canonical typed ingress/grounding/evidence layer. The cognitive substrate should add a memory lifecycle and event-log layer around it, not create competing versions of `Observation`, `EventFrame`, `GroundedConceptGraph`, or `CommunicationResult`.

## 2. Durable memory-event envelope

The memory layer should wrap or reference existing communication objects with only the lifecycle fields that are missing:

| Field | Meaning |
|---|---|
| `event_id` | Stable event identifier; use existing content-derived IDs where they fit |
| `schema_version` | Version of the memory-event wrapper |
| `recorded_at` | When Symthaea recorded the event |
| `valid_time` | Time or interval in the world to which it applies, when known |
| `source_refs` | Original observations, documents, tool outputs, or parent records |
| `content_digest` | Digest of canonical serialized content and relevant attachments |
| `producer` | Component/model/tool identity and version; align with existing Provenance |
| `privacy_policy` | Retention, access, deletion, and disclosure constraints |
| `lifecycle` | Candidate, accepted, contested, superseded, retracted, expired, or rejected |

Do not overload one timestamp for both record time and valid time. Do not treat source trust as claim confidence. Prefer references to existing objects over copied nested payloads.

## 3. Observation (reuse SignalObservation)

A durable observation should normally reference or embed the existing `SignalObservation` type from `symthaea-communication`. It records what a sensor, person, document, API, or tool supplied.

Required semantic fields:
- modality and source identity;
- raw-content reference or content digest;
- observed event time, received time, and clock uncertainty if available;
- extraction/transcription method and version;
- integrity and authentication result;
- privacy and retention constraints;
- whether the source is direct observation, reported observation, or transformed material.

An observation should be append-only under normal operation. Corrections are new linked records. Where privacy rules require deletion, the system must execute the defined erasure workflow and must not pretend that an immutable log overrides those requirements.

## 4. Claim and belief lifecycle (build on MeaningHypothesis)

A claim is a proposition about the world, not an embedding or a text summary. `MeaningHypothesis` already provides a strong candidate representation through event frames, composition, counter-hypotheses, supporting evidence, contradicting evidence, and confidence. Extend/adapt it only where the missing lifecycle and temporal fields cannot be represented cleanly.

Represent the proposition using an existing typed structure where suitable, such as the current EventFrame/ConceptGraph types. The contract must support:

- subject, predicate, object or typed event roles;
- qualifiers, polarity, modality, units, and quantities;
- temporal scope and conditions;
- epistemic status;
- calibrated probability or confidence, when the task permits meaningful calibration;
- evidence references and the exact relation between evidence and proposition;
- conflicting claims, supersession, and retraction links;
- derivation method and model/tool version.

Recommended epistemic states:
- **Observed:** directly recorded by a sensor or measurement instrument.
- **Reported:** asserted by a source but not independently established.
- **Inferred:** derived from observations or other claims.
- **Predicted:** forecast about a future or unobserved state.
- **Contested:** credible evidence conflicts.
- **Unknown:** insufficient or unavailable support.
- **Retracted:** no longer accepted; retain the retraction reason and lineage where legally permitted.

These labels are not a ranking of confidence. A reported claim may be highly credible but remains reported until independently established. An inferred claim may be well supported but is still an inference.

## 5. Episode and experience

An Episode should represent a temporally ordered experience, not just a text chunk.

It should bind:
- context snapshot and active goal;
- observations and events in order;
- action proposals and executed actions;
- preconditions and relevant environment state;
- outcomes and outcome-observation references;
- expected vs. actual result;
- prediction errors and uncertainty;
- provenance for every derived summary;
- whether the episode was physical, simulated, replayed, or counterfactual.

A counterfactual episode must never be presented as an observed event.

## 6. Prediction

A Prediction must specify:
- target variable, event, or state;
- forecast horizon and valid-time interval;
- conditioning evidence and assumptions;
- predictive distribution or interval, not just a point when uncertainty matters;
- model and parameter version;
- calibration metadata;
- resolution event or expiry rule.

After the horizon passes, the prediction should be scored against an independently observed outcome. Failed predictions are valuable learning data and must not be silently overwritten.

## 7. Intervention

An Intervention represents a proposed change to a variable or action in a causal model.

It must declare:
- intervention target and value/action;
- baseline state;
- model and causal assumptions;
- preconditions and constraints;
- predicted outcome and uncertainty;
- whether the test is simulated, controlled experimental, or real-world;
- observed post-intervention state when available;
- deviations from the predicted outcome.

A simulation result supports a statement about the simulator under its assumptions. It does not automatically support a claim about the physical world.

## 8. Plan and action

A Plan should include:
- goal and success criteria;
- candidate actions and dependencies;
- expected value and uncertainty;
- cost, latency, energy, and resource requirements;
- risks, reversibility, and failure conditions;
- required authority and approval;
- verification plan.

An Action record distinguishes proposed, authorized, attempted, executed, and observed-complete states. It must not infer successful completion merely because a tool call returned success or an actuator received a command.

## 9. Verification receipt

A VerificationReceipt should contain:
- artifact/claim/action digest;
- verifier identity and version;
- exact checks performed;
- test fixtures and negative controls;
- result: pass, fail, inconclusive, or not-run;
- evidence and logs;
- timestamp and environment;
- scope and explicit limitations.

A heuristic check may return HeuristicsPassed. It must not be promoted to SemanticVerified unless a separate proposition-level verifier actually performs the required check. A skipped check is not a pass. A queued runner is not a pass. A local test is not a physical-world measurement.

## 10. Computational mechanism contract

Each mechanism should be invokable through a common envelope while preserving its own inputs and outputs.

Suggested conceptual fields:
- mechanism ID and version;
- accepted input types;
- output type and schema version;
- declared guarantees and known failure modes;
- estimated cost and actual cost;
- timeout and resource limits;
- uncertainty and assumptions;
- evidence/source lineage;
- state mutations proposed (not silently committed);
- verifier requirements.

Candidate mechanisms include:
- exact relational lookup;
- BM25 and lexical retrieval;
- HDC/ANN retrieval;
- graph traversal and rule evaluation;
- CfC/LTC and SSM sequence processing;
- Transformer and multimodal model inference;
- symbolic solver, SMT, theorem prover, or program analyzer;
- causal model and simulator;
- action/tool executor;
- independent verifier.

A mechanism should return a candidate result and proposed state delta. The central state manager decides whether to commit it after policy and verification checks.

## 11. Retrieval and belief update rules

1. HDC similarity, embedding distance, recency, or frequency may influence retrieval ranking. None independently establishes truth.
2. Retrieval should preserve exact source references and the matching spans/records used to support an answer.
3. Conflicting evidence should be represented, not averaged away into a single embedding.
4. Temporal qualifiers must survive summarization: “was true in 2024” is not “is true now.”
5. A new observation should not automatically overwrite an older claim; it should trigger validation, contradiction assessment, or supersession.
6. Memory consolidation should produce derivation links from semantic claims back to supporting episodes and observations.
7. User-provided material, tool output, model-generated content, and independently verified facts must remain distinguishable.

## 12. Compute allocation contract

A routing policy should receive:
- task requirement and quality threshold;
- current uncertainty and unresolved contradictions;
- available evidence and possible retrieval routes;
- candidate mechanisms and their measured capability profiles;
- latency, memory, compute, energy, and monetary budgets;
- failure severity and action reversibility.

It should return:
- selected mechanism or sequence of mechanisms;
- expected utility and estimated cost;
- reason and fallback policy;
- verification plan;
- reason for abstaining, when applicable.

The first reference policy must be deterministic and inspectable. A learned router is a later experimental arm.

## 13. Authority and verification boundary

Keep four distinct decisions:

1. **Epistemic support:** Is the claim supported by evidence?
2. **Technical validity:** Does the computation or proposed action satisfy its technical contract?
3. **Authorization:** Is this actor allowed to perform this action under the relevant policy?
4. **Outcome verification:** Did the intended effect actually occur?

Mycelix authority and provenance mechanisms can support the policy/evidence layer, but consensus, reputation, or authorization does not make a factual proposition true. Symthaea cognition must not grant itself authority.

## 14.1 Current Rust prototype mapping

The research branch currently provides an additive first implementation:

| Contract concept | Rust surface |
|---|---|
| Durable record wrapper | EvidenceLinkedMemoryRecord |
| Observation / hypothesis payload | MemoryRecordPayload::Observation / MemoryRecordPayload::MeaningHypothesis |
| Valid time | ValidTimeInterval |
| Initial memory state | InitialMemoryState |
| Lifecycle event | MemoryLifecycleEvent |
| Lifecycle transition | MemoryLifecycleTransition |
| Deterministic log replay | replay_lifecycle |
| Historical lifecycle replay | replay_lifecycle_as_of |
| Bitemporal retrieval | CognitiveMemoryStore::records_valid_at(valid_at, known_at) |
| SQLite persistence | CognitiveMemoryStore |

The SQLite store uses separate namespaced tables and a v2 schema. It persists normalized source/evidence links and lifecycle-event references, validates that all referenced records exist and were recorded no later than the dependent record/event before committing, and replays the complete lifecycle inside the append transaction. The v1-to-v2 migration performs the same chronology checks and replays every complete record history before setting the new schema version. Its bitemporal query API accepts both a world-valid timestamp and a system-knowledge timestamp, returning each matching record with the lifecycle state reconstructed at that historical knowledge time. A v1-to-v2 migration reconstructs these links from serialized records/events, normalizes legacy contest references, replays every complete event history, and fails closed on orphan references, chronological violations, or invalid transitions. Explicit privacy erasure cascades through derived records and lifecycle targets so that descendants cannot retain dangling or disallowed source content. The prototype resolves evidence IDs to persisted memory records; a distinct evidence-artifact store remains a design option. Existing semantic, episodic, and conversation subsystems are not yet migrated.

The tests now include cross-record reference rejection, future-reference rejection, transactional invalid-event rejection, valid/knowledge-time replay, v1-to-v2 migration and invalid-history rejection, evidence-backed conflict resolution, and transitive erasure. They are authored but have not been compile- or run-verified in the current execution environment. Treat the implementation as a reviewable prototype until exact-head Rust validation succeeds.

## 14. Schema evolution requirements

- Every serialized object is versioned.
- Migrations are deterministic and tested against frozen old fixtures.
- Unknown fields and unsupported versions fail safely.
- Canonical serialization is specified before content digests are compared.
- A schema migration must preserve provenance, temporal scope, epistemic state, and supersession links.
- New fields must not silently acquire inferred defaults that turn unknown into known.
