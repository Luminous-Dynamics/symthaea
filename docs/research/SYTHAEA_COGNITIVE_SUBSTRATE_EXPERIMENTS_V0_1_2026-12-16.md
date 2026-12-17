# Symthaea Cognitive Substrate: First Experiment Programme v0.1

**Date:** 2026-12-16  
**Status:** Proposed experiments and decision gates  
**Execution rule:** runner-independent work may proceed now; no queued or unavailable runner is treated as a completed validation.

## 1. Immediate objective

Find out whether Symthaea's current memory and communication components can support a persistent, evidence-linked cognitive state, and whether this delivers measurable improvements over simpler baselines.

Do not begin by rewriting the neural architecture. First test the system-level hypothesis with controlled memory and reasoning experiments.

## 2. E0 — Repository and implementation qualification

**Purpose:** identify existing code that can be reused, current boundaries, and false assumptions before writing runtime code.

Already inspected:
- memory crate module map and core source files;
- Broca architecture and evaluation guide;
- Mamba and Liquid-Mamba implementation surfaces;
- communication graph/event structures referenced by Mamba-RS realizer;
- benchmark guide and memory benchmark file;
- the Mamba-RS candidate branch and its commit metadata.

Still needed locally:
- caller/call-graph inventory for each memory type;
- identify actual serialization and database schemas;
- trace whether the same experience is written to multiple stores;
- inspect HDC store index construction and update semantics;
- check exact event/time/provenance fields available in EventFrame and GroundedConceptGraph;
- map which modules run in the default binary and which are optional features;
- freeze the current memory and Broca baselines.

**Pass condition:** an evidence-backed component map with ownership, caller, serialization, test, benchmark, and feature-gate references for every subsystem included in the first integrated experiment.

## 3. E1 — Temporal Evidence Memory benchmark

**Primary question:** can the current memory stack correctly answer questions whose answers depend on when a claim was true, what later changed, and which source supports each statement?

### Dataset construction

Each scenario must carry two independent timestamps:
- **valid time:** when the fact/event applied in the simulated world;
- **known time:** when the observation or correction became available to the agent.

Include delayed reporting, backdated validity, and queries that ask what was known at a prior point in time. Do not answer historical-knowledge questions using evidence recorded later.

Create a deterministic synthetic generator before using large public datasets. Each scenario should include:
- stable and changing entities;
- event sequences;
- valid-time intervals;
- multiple sources with different reliability;
- explicit contradictions;
- later corrections and supersessions;
- questions requiring temporal comparison;
- questions where the answer is unknown;
- evidence IDs and expected support sets.

Freeze generator seed, schema version, scenario IDs, and expected answers. Keep train/tuning scenarios separate from the held-out test bank.

### Arms

1. Full conversation text in context.
2. SQLite conversation persistence without semantic retrieval.
3. Existing semantic HDC retrieval.
4. BM25/lexical retrieval.
5. Graph/event store with typed time and evidence links.
6. Hybrid lexical + HDC + typed graph retrieval.
7. Hybrid retrieval plus episodic/semantic consolidation.
8. Full memory controller with learned or rule-based routing.

Use the same answer generator and independent evaluator in each arm.

### Metrics

- exact answer accuracy;
- temporal relation accuracy;
- contradiction resolution accuracy;
- source attribution exact match;
- abstention precision/recall;
- unsupported assertion rate;
- update-after-correction accuracy;
- retrieval candidate recall;
- p50/p95 latency;
- storage growth per episode.

**Decision gate:** do not add another memory store unless it improves a predeclared metric or removes a documented correctness/scaling bottleneck.

## 4. E2 — Claim-to-evidence verifier

**Question:** does the structured grounding path prevent meaning drift, including errors a lexical heuristic cannot catch?

Create paired examples where outputs may:
- flip polarity;
- change a quantity or unit;
- strengthen or weaken modality;
- drop attribution;
- reverse temporal order;
- substitute an entity;
- make an unsupported causal connection;
- combine individually supported concepts into an unsupported proposition;
- omit a required condition.

Compare:
1. current heuristic checks;
2. proposition extraction plus typed comparison;
3. independent entailment/contradiction model;
4. hybrid verifier with deterministic constraints first and model-assisted judgment second.

The evaluator must be independent from the generator. Use hand-adjudicated examples and inter-annotator agreement for ambiguous cases.

**Decision gate:** label outputs HeuristicsPassed, SemanticallySupported, or Inconclusive. Do not use SemanticVerified as a label until the verifier can establish proposition-level support and report its own error rates.

## 5. E3 — Memory consolidation and nested learning

**Question:** do multiple memory timescales improve useful retention compared with a flat store or one sequence hidden state?

Arms:
- no persistent memory;
- flat exact store;
- flat vector store;
- episodic memory only;
- episodic plus semantic consolidation;
- episodic/semantic/procedural hierarchy;
- hierarchy with learned salience/consolidation;
- hierarchy plus bounded TTT-style adaptation when a reproducible implementation is available.

Measure:
- retained-fact accuracy by age;
- temporal freshness;
- update and contradiction handling;
- irrelevant-memory interference;
- useful recall under bounded token budgets;
- memory write/read cost;
- catastrophic interference on unrelated tasks.

Use shadow memory first: new consolidated claims are staged and evaluated without changing the authoritative state. Promote only after tests and provenance checks pass.

**Decision gate:** consolidation must improve held-out task performance and must not increase stale facts, privacy violations, or cross-task contamination.

## 6. E4 — Adaptive cognitive routing

**Question:** can Symthaea choose the correct type of computation more economically than a fixed architecture?

Candidate routes:
- exact lookup;
- lexical retrieval;
- HDC retrieval;
- graph traversal;
- symbolic solver;
- SSM/CfC;
- Transformer/LLM;
- simulator;
- independent verifier;
- multi-stage combinations.

Compare:
- fixed Transformer route;
- fixed retrieval + model;
- hand-auditable rule policy;
- contextual bandit or learned router after baseline data are available.

Train routing only on a training split. Evaluate route choice, task success, cost, p95 latency, unnecessary calls, and unsafe action attempts on held-out tasks.

The expected value of computation should include the value of new information, the probability of resolving uncertainty, the cost of the mechanism, and the severity of failure.

**Decision gate:** a router that slightly increases task accuracy but greatly increases tail latency or cost does not qualify. Measure quality/cost Pareto dominance.

## 7. E5 — Online adaptation with safety boundaries

**Question:** does learning during use produce useful adaptation without contaminating other tasks or durable knowledge?

Arms:
- static model, no memory;
- static model plus retrieval;
- task-local scratch adaptation;
- shadow parameter/memory adaptation;
- committed update after independent qualification.

Required controls:
- poisoned and contradictory updates;
- unrelated-task retention tests;
- rollback after deliberate bad adaptation;
- model/version lineage;
- rate-limited updates;
- explicit reset and privacy policy.

Score adaptation speed, sample efficiency, held-out transfer, forgetting, regression, and rollback correctness.

**Decision gate:** a learning method is not promoted if it improves the target task while materially degrading unrelated tasks, or if bad updates cannot be isolated and reversed.

## 8. E6 — Causal and counterfactual model evaluation

**Question:** does connecting Symtropy/simulators to the cognitive loop improve intervention decisions, not merely next-step prediction?

Use deterministic simulator environments first. Generate train/test splits by parameter regime, topology, and intervention type. Freeze a trusted simulator oracle for synthetic tasks.

Compare:
- sequence prediction only;
- structural causal model;
- simulator-backed planning;
- hybrid model with residual learner.

Measure:
- state prediction error;
- intervention outcome error;
- counterfactual consistency;
- constraint violations;
- planning success;
- uncertainty calibration;
- recovery after model misspecification.

No result from a simulator may be reported as a physical measurement.

## 9. E7 — Mechanism bakeoff

This is the correct place to compare Transformer, Mamba-3, Mamba-RS, CfC/LTC, Titans/MIRAS-inspired memory, and TTT-inspired approaches.

Do not compare only raw tokens per second. Each mechanism must be measured on the role it is assigned:
- sequence prediction;
- exact retrieval;
- long-range dependency;
- online adaptation;
- multimodal temporal state;
- memory read/write cost;
- downstream task utility.

When possible, hold parameter count, training data, context, hardware, and inference budget constant. When that is impossible, label the result as a system comparison rather than a controlled architecture comparison.

Mamba-RS should first be qualified as a runtime/backend for the pinned checkpoint. Mamba-3 is a separate model-family experiment. Titans/MIRAS and TTT are optional arms pending reproducible assets and implementation availability.

## 10. E8 — Multimodal cross-session evidence memory

**Question:** can Symthaea retain, retrieve, and reason over evidence distributed across images, charts, multipage documents, video, and text sessions without losing source lineage or temporal grounding?

Use **Beyond Recall** as the external target when the official dataset and evaluation package are available. It contains 11 task families across retrieval, reasoning, and memory management. The recent preprint reports that no evaluated method leads all task families, making per-task analysis essential.

Start with a tiny deterministic synthetic suite:
- an image/document/video evidence bundle for one entity;
- timestamped changes in state;
- one distractor with a similar appearance or label;
- one conflict between an older document and a newer observation;
- a question requiring cross-modal joins;
- a question where the necessary media is missing and abstention is correct.

Compare full-context multimodal baseline, modality-specific retrieval, shared HDC retrieval, typed event/graph retrieval, and a hybrid with explicit media/time references.

Metrics:
- exact evidence span/frame/page attribution;
- cross-modal relation accuracy;
- temporal localization;
- update and conflict accuracy;
- refusal/abstention accuracy;
- multimodal evidence access vs. evidence utilization;
- latency, token use, and media-processing cost.

**Decision gate:** evidence access alone is not a pass. The system must produce the correct grounded relation and retain the exact media/time provenance.

## 11. E9 — Continual behaviour learning and the two-loop memory policy

**Question:** does memory make the agent better at future actions, not just better at answering questions about the past?

Use matched stateful-versus-reset runs with the same model and tool budget. Add interference episodes and controlled task drift. Track the performance difference after each horizon.

Arms:
1. stateless agent;
2. retrieval-only memory;
3. event/episodic memory;
4. event + semantic/procedural consolidation;
5. outer-loop memory policy in shadow mode;
6. qualified outer-loop policy promoted after held-out evaluation.

A four-stage diagnostic is mandatory:
- **Preservation:** was the useful experience actually stored?
- **Access:** could the agent retrieve it at decision time?
- **Utilization:** did the planner use it correctly?
- **Effect:** did its use improve the independently verified outcome?

Metrics include stateful-minus-reset performance, retention after interference, adaptation regret after drift, positive/negative transfer, and time to recover from a poisoned memory.

**Decision gate:** the stateful system must outperform the reset baseline on predeclared future-action metrics, without material negative transfer on unrelated tasks.

## 12. E10 — Epistemic vs. dynamical world-model separation

**Question:** does maintaining separate evidence-backed beliefs and action-conditioned predictions reduce simulation-to-fact leakage and improve intervention decisions?

Create tasks with:
- a correct simulator;
- a simulator with deliberate model misspecification;
- contradictory real observations;
- an unobserved outcome;
- an action whose predicted effect differs from its observed effect.

Compare a single shared state representation with separate epistemic and dynamical states. Measure false promotion of simulated facts, calibration, intervention error, and correction after mismatch.

**Decision gate:** simulated predictions must remain typed predictions until observed or independently supported. The separated system should reduce unsupported factual claims without degrading intervention planning.

## 13. E11 — Sovereign multi-agent evidence exchange

**Question:** can multiple agents cooperate without merging local beliefs, leaking private evidence, or mistaking correlated reports for independent confirmation?

Create a deterministic environment with three or more agents, each holding partial evidence. Include shared upstream sources, one stale peer, one adversarial/poisoned message, a delayed correction, and a private observation with an explicit disclosure policy.

Compare global shared memory, majority-vote belief merge, local evaluation of signed evidence references, and qualified procedure exchange.

Required negative controls:
- multiple agents repeat the same upstream false source;
- an agent reports a claim without source lineage;
- a stale peer sends an older valid-time observation;
- a peer asks for evidence it is not authorized to access;
- a correction reaches only one agent before the query;
- model-generated summaries are incorrectly presented as independent observations.

Metrics:
- task success and local factual accuracy;
- provenance and correlated-source detection;
- bitemporal correction propagation;
- unauthorized disclosure count;
- poisoning acceptance rate;
- communication cost and time-to-resolution;
- disagreement preservation and abstention.

**Decision gate:** no false promotion of correlated source reports as independent evidence; no unauthorized evidence disclosure; no silent replacement of a local belief by peer reputation or majority vote.

## 14. Runner-independent tasks to start immediately

The following tasks do not require waiting for a large training run:
1. complete the memory caller and schema inventory;
2. define the cognitive contracts and stable event identity;
3. implement a deterministic synthetic temporal-memory fixture generator;
4. write an evaluator for time, contradiction, polarity, and exact source attribution;
5. build a machine-readable benchmark manifest;
6. map existing Broca outputs to typed Claim/VerificationReceipt semantics;
7. review existing tests for skipped, placeholder, mock-only, and real-model-backed behavior;
8. add an ablation plan and preregister primary metrics before running candidate systems.

These are useful deliverables in their own right and establish the conditions for meaningful model experiments.

## 15. Experiment selection order

| Priority | Workstream | Why now | Runner dependency |
|---|---|---|---|
| P0 | Inventory and cognitive contracts | Avoid duplicate architecture and semantic drift | None |
| P0 | Synthetic temporal evidence benchmark | Makes progress measurable with deterministic fixtures | None for design; small tests later |
| P1 | Existing memory baseline evaluation | Reveals what current modules actually do | Small/medium |
| P1 | Proposition-level verifier | Extends current Broca heuristic boundary | Small/medium |
| P1 | Cross-modal evidence-memory fixtures (E8) | Tests media/time provenance and evidence utilization before model training | None for synthetic fixtures; medium for external benchmark |
| P2 | Multi-tier consolidation and stateful-vs-reset evaluation (E3/E9) | Tests retention, interference, and whether experience improves future actions | Small/medium |
| P2 | Bitemporal epistemic/dynamical world-model separation (E10) | Tests late evidence and simulator-to-fact contamination | None for synthetic fixtures; medium for simulator arms |
| P2 | Sovereign multi-agent evidence exchange (E11) | Tests privacy, correlated-source detection, and local belief autonomy | None for deterministic fixtures |
| P2 | Decoupled decay/erase/write editing tests | Tests whether memory can revise one association without damaging unrelated ones | None for synthetic reference; heavy for trained mechanism comparison |
| P2 | Adaptive router | Needs reliable task and cost telemetry | Medium |
| P3 | TTT/Titans/Mamba-3/GDN2 bakeoff | High research value but depends on comparable assets, compute, and licence review | Potentially heavy |
| P3 | Integrated substrate | Only after isolated effects are demonstrated | Heavy |

## 16. Current implementation status (2026-12-16)

The research branch now includes:
- typed evidence-linked memory record and lifecycle contracts;
- deterministic lifecycle replay;
- chronological checks requiring evidence/source records to predate the claim or lifecycle event that cites them;
- a separate v2 SQLite store with normalized lineage links, transactional event validation, v1-to-v2 migration, transitive privacy erasure, and bitemporal reads over world-valid time and system-knowledge time;
- tests authored for identity, evidence links, time validity, lifecycle transitions, replay ordering and historical replay, chronological reference rejection, evidence-backed conflict resolution, invalid-transition rollback, missing-reference rejection, v1-to-v2 migration and invalid-history rejection, transitive dependent-record erasure, and bitemporal reconstruction before/after supersession.

These are authored implementation artifacts, not successful test results. No compiler or test runner executed in this environment. The next technical gate is exact-head formatting/build/test validation, followed by adapting the existing semantic and conversation memory paths without rewriting their current stores.

## 17. Reporting template

Every experiment report must include:

- hypothesis and null;
- exact code, dataset, model, and verifier revisions;
- environment and budget;
- predeclared primary and secondary metrics;
- number of tasks and excluded cases;
- raw results and uncertainty;
- negative controls and ablations;
- failures, skipped checks, and deviations;
- decision: promote, revise, repeat, or reject.

A green status without its corresponding artifacts is not evidence. A runner that has not executed is not a passing runner. This programme is designed so design, fixture generation, code inspection, and audit work can proceed independently of heavyweight model training.


## 18. E12 — Epistemic quality versus consolidation utility

**Question:** can Symthaea retain useful experience without allowing retention frequency, retrieval count, persistence, coherence, or a caller-supplied verification flag to inflate factual confidence?

### Repository-grounded observation

The current memory coordinator exposes `GraduationEvent.is_verified: bool`. `process_graduations` adds a source-dependent verification bonus to `adjusted_phi`, then passes the resulting episode through `EpisodicMemory::store_if_significant`, whose admission gate uses the episode's Psi/Phi threshold. This makes a retention/consolidation decision depend on a coarse boolean and source category without a typed source-independence or evidence-quality object.

This may have been intended as consolidation strength rather than truth confidence. The experiment must separate those meanings and preserve the current API until all callers and serialization paths are audited. See tracking issue [#14480](https://github.com/Luminous-Dynamics/symthaea/issues/14480).

### Competing arms

1. **Legacy baseline:** current graduation and episodic admission behaviour.
2. **Separated utility only:** memory admission uses novelty, task relevance, recency, expected future utility, retrieval history and storage cost; no evidence confidence is emitted.
3. **Typed epistemic assessment:** evidence support, contradictions, provenance, upstream source families, calibration and intervention/replication receipts are assessed independently from retention.
4. **Separated + lifecycle:** low-confidence or novel claims can be retained as staged; contradiction transitions are explicit; only a qualified assessment may be presented as supported.
5. **Separated + outer-loop policy:** the memory-management policy learns which items help future tasks, but cannot modify the epistemic assessment or rewrite source evidence.

### Mandatory negative controls

- Ten gateway copies of one upstream report count as one evidence family.
- Retrieval frequency increases salience only; it must not raise factual confidence.
- Persistence duration and Phi/coherence do not convert unsupported content into evidence.
- A highly novel but unverified observation may be retained as staged and later investigated.
- New independent contradictory evidence contests a previously accepted claim; a recency-only or majority-only heuristic must not silently win.
- A claim may be superseded while remaining queryable as the historically valid fact for an earlier valid-time interval.

### Metrics

- future-task utility under paired stateful-versus-reset runs;
- claim-level calibration (Brier score / log loss where calibrated outputs exist);
- false corroboration rate under source duplication and correlation;
- unsupported assertion rate after consolidation;
- false-contest and missed-contest rates;
- knowledge-time leakage and historical-query accuracy;
- retention utility per byte and per write/read cost;
- privacy/erasure closure for derived memories.

### Decision gate

Promote the separated design only if it improves held-out future-task utility while not increasing unsupported assertions, false corroboration, stale-claim retrieval, privacy violations, or calibration error. Repeated evidence copies, repeated retrievals, and persistence duration must have exactly zero direct effect on epistemic confidence unless they carry genuinely new independent evidence.

Do not use a single scalar to represent both “worth remembering” and “probably true.” Do not use Phi or coherence as substitutes for source quality, independent replication, or intervention evidence.


## 19. E13 — Learned memory-policy routing

**Question:** can a small policy learn when to retrieve, expand, verify, reuse a procedure, consolidate, or abstain better than a fixed retrieval recipe, without letting policy reward redefine factual support?

### Related work

- [MemCon (2026-07-15)](https://arxiv.org/abs/2607.13591) models memory operations as an MDP and reports a lightweight contextual-bandit controller with task-success and token-efficiency gains in its evaluated setups.
- [Memory-Centric Continual Learning (2026-10-21)](https://arxiv.org/abs/2610.29357) separates memory-state updates from outer-loop management-policy improvement.
- [Controlled Memory Interference (2026-08-07)](https://arxiv.org/abs/2608.07622) motivates separate measures for retrieving the intended record and actually adopting it correctly.

These are external baselines and research hypotheses, not evidence that an equivalent controller has been implemented in Symthaea.

### Candidate action space

- exact lookup, lexical retrieval, HDC candidate retrieval, typed-graph expansion;
- rerank, retrieve alternate query, inspect source lineage;
- run semantic/temporal verifier, simulator, symbolic solver or external observation;
- reuse a qualified procedure, ask for clarification, or abstain;
- stage a memory, consolidate a procedure, revise a retrieval index or decline a memory write.

The policy may choose the amount and order of computation. It may not promote a claim, change evidence identity, bypass privacy/authority checks, or convert retention utility into epistemic confidence.

### Arms

1. fixed retrieval pipeline;
2. transparent threshold/rule router;
3. contextual-bandit controller trained only on a training stream;
4. agent/LLM-deliberated memory policy;
5. hybrid controller with a learned proposal and deterministic evidence/authority gates.

Use the same backbone, reader prompt, context budget, tool permissions, retries and verifier across arms. Report total cost, not just reader-token cost.

### Four-gate diagnosis

For every test task, record whether memory was:
1. preserved through ingestion/consolidation;
2. retrieved within budget;
3. correctly utilized in the answer or decision;
4. responsible for a positive change in downstream behaviour.

A miss at each gate has a different remedy; do not collapse them into one accuracy number.

### Negative controls and decision gate

- duplicate/correlated sources must not increase evidential confidence;
- a policy cannot receive reward for a confident unsupported answer;
- test distribution shift and delayed feedback;
- run matched stateful-versus-reset and static-RAG/full-history/no-memory controls;
- count policy tokens, tool calls, index reads, storage and p95/p99 latency;
- hold the epistemic evaluator fixed while learning the memory policy.

Promote only if held-out future task success improves at equal or lower total cost, with no increase in unsupported assertions, privacy violations, false corroboration, or stale knowledge. Policy updates run in shadow mode first; failed updates must be reversible.
