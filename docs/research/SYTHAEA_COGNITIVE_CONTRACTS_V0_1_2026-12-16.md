# Symthaea Cognitive Contracts v0.1

**Date:** 2026-12-16  
**Status:** Proposed interface contract; no Rust API or schema migration is implied.

## Purpose

Define the smallest shared semantic contract that lets heterogeneous mechanisms cooperate without collapsing all knowledge into a universal vector representation.

The first implementation should adapt existing `EventFrame`, `GroundedConceptGraph`, memory, and verification types wherever possible. This document is a semantic specification, not a request to duplicate those types.

## 1. Common envelope

Every persistent or returned cognitive object should carry a common envelope:

| Field | Meaning |
|---|---|
| `id` | Stable identifier for this record |
| `kind` | Observation, claim, episode, prediction, intervention, plan, action, receipt, or other declared type |
| `schema_version` | Version of the record contract |
| `recorded_at` | When Symthaea recorded the object |
| `valid_time` | Time or interval in the world to which the content applies, when known |
| `source_refs` | Sources, parent records, or evidence IDs |
| `content_digest` | Digest of canonical serialized content and relevant attachments |
| `producer` | Component/model/tool identity and version |
| `trust_context` | Source authenticity and trust assessment, distinct from truth |
| `privacy_policy` | Retention, access, and disclosure constraints |
| `status` | Candidate, accepted, contested, superseded, retracted, expired, or rejected |

Do not overload one timestamp for both record time and valid time. Do not treat a source trust score as claim confidence.

## 2. Observation

An Observation records what a sensor, person, document, API, or tool supplied.

Required semantic fields:
- modality and source identity;
- raw-content reference or content digest;
- observed event time, received time, and clock uncertainty if available;
- extraction/transcription method and version;
- integrity and authentication result;
- privacy and retention constraints;
- whether the source is direct observation, reported observation, or transformed material.

An observation should be append-only under normal operation. Corrections are new linked records. Where privacy rules require deletion, the system must execute the defined erasure workflow and must not pretend that an immutable log overrides those requirements.

## 3. Claim

A Claim is a proposition about the world, not an embedding or a text summary.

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

## 4. Episode and experience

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

## 5. Prediction

A Prediction must specify:
- target variable, event, or state;
- forecast horizon and valid-time interval;
- conditioning evidence and assumptions;
- predictive distribution or interval, not just a point when uncertainty matters;
- model and parameter version;
- calibration metadata;
- resolution event or expiry rule.

After the horizon passes, the prediction should be scored against an independently observed outcome. Failed predictions are valuable learning data and must not be silently overwritten.

## 6. Intervention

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

## 7. Plan and action

A Plan should include:
- goal and success criteria;
- candidate actions and dependencies;
- expected value and uncertainty;
- cost, latency, energy, and resource requirements;
- risks, reversibility, and failure conditions;
- required authority and approval;
- verification plan.

An Action record distinguishes proposed, authorized, attempted, executed, and observed-complete states. It must not infer successful completion merely because a tool call returned success or an actuator received a command.

## 8. Verification receipt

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

## 9. Computational mechanism contract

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

## 10. Retrieval and belief update rules

1. HDC similarity, embedding distance, recency, or frequency may influence retrieval ranking. None independently establishes truth.
2. Retrieval should preserve exact source references and the matching spans/records used to support an answer.
3. Conflicting evidence should be represented, not averaged away into a single embedding.
4. Temporal qualifiers must survive summarization: “was true in 2024” is not “is true now.”
5. A new observation should not automatically overwrite an older claim; it should trigger validation, contradiction assessment, or supersession.
6. Memory consolidation should produce derivation links from semantic claims back to supporting episodes and observations.
7. User-provided material, tool output, model-generated content, and independently verified facts must remain distinguishable.

## 11. Compute allocation contract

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

## 12. Authority and verification boundary

Keep four distinct decisions:

1. **Epistemic support:** Is the claim supported by evidence?
2. **Technical validity:** Does the computation or proposed action satisfy its technical contract?
3. **Authorization:** Is this actor allowed to perform this action under the relevant policy?
4. **Outcome verification:** Did the intended effect actually occur?

Mycelix authority and provenance mechanisms can support the policy/evidence layer, but consensus, reputation, or authorization does not make a factual proposition true. Symthaea cognition must not grant itself authority.

## 13. Schema evolution requirements

- Every serialized object is versioned.
- Migrations are deterministic and tested against frozen old fixtures.
- Unknown fields and unsupported versions fail safely.
- Canonical serialization is specified before content digests are compared.
- A schema migration must preserve provenance, temporal scope, epistemic state, and supersession links.
- New fields must not silently acquire inferred defaults that turn unknown into known.
