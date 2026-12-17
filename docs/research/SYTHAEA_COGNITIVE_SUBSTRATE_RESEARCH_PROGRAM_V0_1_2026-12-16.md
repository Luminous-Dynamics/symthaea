# Symthaea Cognitive Substrate: Research Program v0.1

**Date:** 2026-12-16  
**Status:** Research proposal and repository-grounded architecture specification  
**Branch base:** `feat/mamba-rs-qualified-v1`  
**Scope:** Architecture, evaluation, and experiment design. No runtime behavior is changed by this document.

## Executive thesis

Symthaea should not be organized around one privileged sequence-model architecture. It should be organized around a **persistent, typed, multi-timescale cognitive state** and a controller that selects the appropriate computational mechanism for each problem.

Transformers, Mamba-family state-space models, CfC/LTC networks, HDC/VSA, graph stores, symbolic solvers, and simulators become replaceable specialists. None is the definition of intelligence, and none is allowed to silently establish truth or authority.

The target is not an unsupported claim that Symthaea will immediately outperform frontier language models at every task. The target is a system-level advantage in sustained cognition: retaining relevant experience, updating beliefs when facts change, reasoning across time, grounding outputs in evidence, selecting computation economically, and verifying consequential actions.

The central research object is therefore not a larger neural network. It is the **cognitive process and its durable state transitions**.

## 1. The proposed paradigm

### 1.1 From sequence model to cognitive process

A sequence model maps a context to a distribution over continuations. A cognitive system must do more:

- maintain a state across tasks and sessions;
- distinguish observation from inference and prediction;
- preserve provenance and temporal validity;
- decide what information to retrieve or acquire;
- choose between approximate and exact mechanisms;
- form and test causal hypotheses;
- plan under resource and authority constraints;
- check outcomes independently;
- learn from the result without corrupting durable state.

This motivates the following process:

1. **Observe:** receive an input with modality, source, time, and integrity metadata.
2. **Ground:** extract entities, events, relations, quantities, modalities, and uncertainty into typed structures.
3. **Record:** append the observation and its provenance to durable history.
4. **Update:** revise working state and candidate beliefs without overwriting the underlying observation history.
5. **Retrieve:** gather relevant episodes, claims, procedures, models, and evidence.
6. **Allocate:** select the cheapest suitable computation that meets the task's quality and risk requirements.
7. **Reason:** use the selected model, solver, graph, or simulator to construct candidate conclusions.
8. **Plan:** identify candidate actions, assumptions, preconditions, expected utility, and resource requirements.
9. **Authorize:** apply the relevant authority policy independently of the cognitive model.
10. **Execute and observe:** record attempted action and independently observed result.
11. **Verify:** assess the result against explicit acceptance criteria.
12. **Consolidate:** update durable memories and model parameters through versioned, reversible procedures.

A generated thought is a candidate. A retrieved record is evidence only for the proposition it actually supports. A simulated result is not a physical observation. A verified proposal is not automatically authorized.

### 1.2 Event-sourced belief kernel

The most important architectural proposal is an **event-sourced belief kernel**.

The authoritative history should preserve typed events such as:

- observations and source documents;
- claims and their supporting evidence;
- predictions and their forecast horizons;
- actions, attempts, and observed outcomes;
- verification receipts;
- corrections, supersessions, and retractions;
- model and policy versions used to derive a conclusion.

Current working memory, semantic graphs, HDC indexes, BM25 indexes, summaries, and neural memories should be materialized views or caches over this record. They can be rebuilt or invalidated. They must not silently become the only surviving copy of the evidence.

This resolves a common failure mode in long-lived agents: a compressed summary may preserve a convenient statement while losing its source, time scope, qualification, or reason for revision.

Use immutable event identifiers and content digests for integrity and lineage. Corrections should normally append a new event that supersedes or disputes an earlier record. Privacy deletion requirements are a separate policy path and must not be defeated by a blanket claim that all history is immutable.

### 1.3 Multiple representations, not one universal embedding

Do not force every form of knowledge into one latent vector.

Use a common typed contract while preserving specialized representations:

- **HDC/VSA:** fast compositional encoding, approximate similarity, binding, and candidate retrieval.
- **Relational/event store:** exact identity, timestamps, temporal intervals, provenance, and transaction boundaries.
- **Knowledge graph:** explicit entities, relations, events, and typed constraints.
- **Neural memory:** learned abstractions and salience, where experiments show a benefit.
- **Temporal models:** continuous dynamics, sequence prediction, and streaming state.
- **Symbolic and formal tools:** exact constraints, theorem proving, program analysis, and deterministic transformations.
- **World models and simulators:** predictions and interventions under declared assumptions.
- **Language and multimodal models:** perception and realization interfaces, selected by task and resource budget.

A shared interface should make these components interoperable without pretending that their internal representations are interchangeable.

### 1.4 Nested, multi-timescale learning

Memory and learning should use distinct time constants and update policies.

| Timescale | State | Typical operation | Persistence rule |
|---|---|---|---|
| Within inference | scratch state and candidates | retrieval, reasoning, rehearsal | discard unless explicitly committed |
| Working/session | active goals, unresolved questions, recent context | revise and prioritize | session-scoped with explicit expiry |
| Episodic | events, actions, outcomes, context | encode and retrieve episodes | durable, provenance-preserving |
| Semantic | generalized propositions and concepts | consolidate repeated supported patterns | versioned, reversible, evidence-linked |
| Procedural | task policies, skills, tool recipes | improve from verified outcomes | shadow evaluation before promotion |
| Structural | routing policy, model parameters, ontology | slow meta-learning | independent qualification and rollback |

The research inspiration includes Nested Learning's multi-level optimization perspective, Titans/MIRAS-style learned memory, and test-time training. These are candidate mechanisms to evaluate, not proof that Symthaea already implements them.

### 1.5 Adaptive computation as a first-class capability

Introduce a cognitive router whose job is to select a mechanism, not to generate the final answer.

A routing decision should consider:

- task type and required output guarantees;
- uncertainty and expected information gain;
- failure severity and reversibility;
- evidence availability and freshness;
- compute, memory, latency, and energy budgets;
- model and tool availability;
- independent verification cost.

Start with explicit, testable rules. Compare them against fixed routing and simple learned policies. Do not begin with a complex learned meta-controller before collecting reliable routing data.

## 2. Repository-grounded starting point

This inventory is based on the public repository tree and source files at the branch base on 2026-12-16. It describes visible modules, not proof that every path is integrated, production-ready, or exercised in one running system.

| Area | Existing anchor | Verified starting point | Research action |
|---|---|---|---|
| Semantic memory | `crates/domains/symthaea-memory/src/semantic.rs` | HDC vector, timestamp, optional category, prediction error, encoding confidence | Add typed evidence and temporal semantics around the existing index |
| Episodic memory | `.../hippocampus.rs`, `.../episodic_replay.rs` | Episodic encode/recall and replay surfaces exist | Evaluate sequence-level event recall, not only vector similarity |
| Cross-tier coordination | `.../coordinator.rs` | Graduation events and shared memory signals coordinate memory tiers | Measure whether consolidation helps held-out tasks |
| Conversation persistence | `.../conversation.rs` | SQLite conversation storage, session resume, and action/outcome records | Align conversation turns with event IDs and evidence lineage |
| Language interface | `src/language/llm_backend.rs`, `src/language/ssm_backend.rs` | Backend abstraction and direct thought path exist | Separate routing, realization, and verification contracts |
| Broca | `crates/domains/symthaea-broca/` | CfC/HDC generation, Candle Mamba wrapper, evaluation tools | Keep decoder claims scoped to measured quality |
| Mamba-RS candidate | `crates/domains/symthaea-broca/src/mamba_rs_realizer.rs` on `feat/mamba-rs-qualified-v1` | Pure-Rust Mamba-RS realization with typed grounding plan and heuristic gate | Treat as a backend candidate; independently qualify it |
| Communication semantics | `crates/core/symthaea-communication/` | `SignalObservation`, `CommunicationUnit`, `EventFrame`, `GroundedConceptGraph`, `MeaningHypothesis`, `CommunicationResult<T>`, `Provenance`, and evidence types exist | Promote as the canonical grounding/evidence interface; add only memory-lifecycle fields that are demonstrably missing |
| Simulation | Symtropy and simulation bridge crates | Existing simulation and engineering environments | Define intervention and counterfactual benchmark contracts |
| Benchmarking | `benches/`, Broca evaluation docs, research protocols | Many internal suites and domain-specific evaluation tools exist | Establish one shared manifest, evidence schema, and reporting protocol |

### Known qualification gaps

1. `benches/memory_benchmark.rs` describes temporal holographic memory as stubbed. Do not count placeholder measurements as completed capabilities.
2. Broca's evaluation guide identifies structured readout as the grounded product path and keeps direct neural generation/Mamba as candidate paths pending quality gates.
3. The Mamba-RS candidate branch is one commit ahead of `main` at the inspected base. Its commit is `80f077175754d66a45a5ad8f106b7a762d7d7409`. It adds `mamba-rs = 0.8.5`, a realizer, and a 12-case BrocaBench fixture. The connector returned no CI statuses or push workflow runs for that SHA at inspection time; this is **not** evidence of a pass or failure.
4. The realizer explicitly distinguishes `HeuristicsPassed` from `SemanticVerified`, and documents that no independent proposition-level semantic parser is yet connected. Preserve this distinction.
5. Its model-backed test is dependent on a locally pinned model directory and can skip when assets are absent. It should be treated as a model smoke/conformance path, not as an external language-quality leaderboard.
6. The legacy Mamba code in `mamba.rs` / `mamba_model.rs` is documented as a Candle Mamba implementation around a Mamba-130M checkpoint. The addition of a Rust Mamba runtime does not make it Mamba-3. Mamba-3 should be a separately evaluated model-family candidate.
7. At the audited base revision, `symthaea-memory` did not depend on `symthaea-communication`; the research branch now adds a one-way dependency and an additive evidence-linked record/SQLite-store prototype. Existing semantic, conversation, and coordinator write paths still do not use that store. This remains an integration seam, not a completed end-to-end capability.

The immediate lesson: build on the existing memory and communication work. Avoid adding a new competing memory store or a second untyped concept graph until an inventory demonstrates a specific missing capability.

## 3. Core contracts and invariants

The detailed v0.1 record definitions are in [Cognitive Contracts](SYTHAEA_COGNITIVE_CONTRACTS_V0_1_2026-12-16.md). The additional architectural hypotheses and design decisions are in [Architecture Extensions](SYTHAEA_COGNITIVE_SUBSTRATE_ARCHITECTURE_EXTENSIONS_V0_1_2026-12-16.md). The critical invariants are:

1. **Evidence and belief are different records.** A belief may reference evidence; it cannot rewrite the evidence.
2. **Similarity is not truth.** Approximate retrieval proposes candidates; a separate process checks support.
3. **Uncertainty is structured.** Reported, observed, inferred, predicted, contested, unknown, and retracted are not interchangeable.
4. **Time is part of meaning.** Valid time and record time must be separately represented where relevant.
5. **Learning is staged.** Candidate adaptations are isolated, evaluated, and reversible before durable promotion.
6. **Authority is external to generation.** Symthaea cannot authorize its own consequential action simply by producing a confident plan.
7. **Verification is independent.** The verifier must not merely repeat the generator's internal score or trust its self-report.
8. **Unknown is a valid outcome.** Missing, ambiguous, stale, conflicting, or unverifiable evidence must not be silently converted into certainty.

## 4. Research hypotheses

Each hypothesis must be preregistered with a baseline, task split, budget, metrics, and a null result.

| ID | Hypothesis | Experiment | Falsifying result |
|---|---|---|---|
| H1 | Typed, provenance-preserving event memory improves temporal and contradiction-sensitive recall over vector-only memory | Same encoder and answer model; vary memory/index architecture | No reliable gain at matched storage and query budget |
| H2 | Separating observations from beliefs reduces unsupported assertions and improves correction after new evidence | Evidence-linked claims vs. summary-only memory | No reduction in unsupported claims or update errors |
| H3 | A task-aware router improves quality per unit cost over one fixed retrieval/reasoning path | Fixed policy vs. rule-based EVC vs. learned router | Added routing cost exceeds task benefit, or quality regresses |
| H4 | Multi-timescale consolidation improves long-horizon retention without increasing stale-belief errors | Flat store vs. episodic/semantic/procedural tiers | No measurable benefit or more update/forgetting failures |
| H5 | Bounded test-time adaptation improves learning on a new task without contaminating unrelated tasks | Stateless, retrieval-only, shadow-adapted, and committed-adapted arms | Gains disappear on held-out tasks or cause regressions |
| H6 | Interventional world models improve action selection beyond observational prediction | Prediction-only vs. intervention-trained/validated simulator | Better observational fit but no intervention accuracy gain |
| H7 | Structured semantic contracts enable useful cross-modal transfer without collapsing modality-specific detail | Shared typed frame plus modality sidecars vs. one embedding | No transfer gain, or increased loss of modality-specific information |

## 5. What would make the work genuinely distinctive

The strongest potential research contribution is the conjunction of:

- evidence-linked, temporally scoped beliefs;
- event-sourced episodic memory;
- multi-timescale consolidation and reversible adaptation;
- task-aware selection of heterogeneous computational mechanisms;
- causal and counterfactual evaluation;
- independently verifiable actions and outputs.

Individual pieces exist in prior research and industry products. The novelty claim must therefore be about a specific tested combination, measurable advantage, or new algorithm—not about inventing memory, agency, or hybrid AI in general.

A publishable claim would look like:

> Under a preregistered long-horizon task suite and fixed model/context/compute budgets, the event-sourced multi-timescale memory architecture improves temporal update accuracy and provenance fidelity over specified vector, graph, and full-context baselines, with measured latency and storage trade-offs.

That is much stronger than asserting a new general intelligence architecture without evidence.

## 6. Roadmap

### Phase 0 — Audit and freeze baselines
- Map existing memory and communication types and their actual callers.
- Freeze current Broca decoder and memory benchmark outputs with exact commits and artifact hashes.
- Mark stubs, skipped suites, simulated paths, and measured paths explicitly.
- Do not wait for a workspace-wide build to start this phase.

### Phase 1 — Contract layer
- Reuse `EventFrame` and `GroundedConceptGraph` if they can carry the needed semantics without breaking existing consumers.
- Add evidence IDs, temporal validity, source lineage, and explicit epistemic status in a backward-compatible design.
- Define append, supersede, retract, and privacy-delete semantics.
- Define a common result envelope for all computational mechanisms.

### Phase 2 — Benchmark-first memory work
- Implement a reproducible local temporal/contradiction benchmark.
- Add LongMemEval and LoCoMo adapters with pinned versions and licenses.
- Compare existing memory modules before adding new ones.
- Make every result include provenance and exact retrieval traces.

### Phase 3 — Adaptive computation
- Build a deterministic router baseline.
- Measure mechanism utility, cost, uncertainty, and failure modes.
- Compare fixed, rule-based, and learned policies.

### Phase 4 — Learning and world models
- Add sandboxed adaptation with shadow state and rollback.
- Evaluate task transfer and negative transfer.
- Connect simulation interventions to measured prediction error and observed outcomes.

### Phase 5 — Integrated prototype
Only integrate components that demonstrated isolated utility. The full substrate must beat the best simpler configuration on task quality, cost, reliability, or a clearly stated Pareto trade-off.

## 7. Non-goals and claim discipline

- Do not claim consciousness, sentience, or human-like understanding from the presence of Φ, GWT, HDC, or biological analogies.
- Do not claim a system is hallucination-free based on a heuristic lexical gate.
- Do not treat internal benchmark scores as external SOTA comparisons.
- Do not infer causal structure from correlation or simulator agreement alone.
- Do not call a branch merged, CI-qualified, or production-ready until its exact evidence supports that statement.
- Do not make architectural complexity itself a success metric.

## 8. Key research references

- [Mamba-3, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8abd2043b71a074278d5f687947bff9c-Abstract-Conference.html): improves state tracking and downstream results within its reported comparison set; evaluate it as a serious SSM baseline, not a universal replacement.
- [Gated DeltaNet-2, NeurIPS 2026](https://github.com/NVlabs/GatedDeltaNet-2): separates channel-wise erase and write gates from decay; author-reported matched-scale results make it an important memory-editing comparator. The official source repository is non-commercial licensed, so do not treat it as an approved product dependency.
- [Kimi Linear](https://arxiv.org/abs/2510.26692): hybrid Kimi Delta Attention with periodic full-attention layers; useful for studying how recurrent compression and exact retrieval complement one another.
- [RWKV-7 Goose](https://arxiv.org/abs/2503.14456): generalized delta-rule recurrence with vector-valued gating; a distinct constant-state sequence-model family worth comparing.
- [Titans + MIRAS, Google Research, 2025-12-04](https://research.google/blog/titans-miras-helping-ai-have-long-term-memory/): learned memory and memory-centric sequence modeling.
- [Learning to (Learn at Test Time), ICML 2025](https://proceedings.mlr.press/v267/sun25h.html): makes the hidden state a model updated by self-supervised learning; its paper also identifies memory-I/O challenges.
- [Nested Learning, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/4309616aaed8e848009bc4a7ef73b493-Abstract-Conference.html): models learning as nested, multi-level and/or parallel optimization processes with different context flows.
- [LongMemEval, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d813d324dbf0598bbdc9c8e79740ed01-Abstract-Conference.html): 500 questions across information extraction, multi-session reasoning, temporal reasoning, knowledge updates, and abstention.
- [LongMemEval V2](https://github.com/xiaowu0162/LongMemEval-V2): agent experience memory over multimodal trajectories, scored on answer accuracy and query latency.
- [LoCoMo, ACL 2024](https://aclanthology.org/2024.acl-long.747/): long conversations, up to 600 turns and 32 sessions, testing long-range temporal and causal recall.

These works motivate experiments; they do not establish that Symthaea has implemented or surpassed their methods. The benchmark protocol gives evaluation details and comparison rules.
