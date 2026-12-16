# Symthaea Cognitive Substrate: Architecture Extensions v0.1

**Date:** 2026-12-16  
**Status:** Proposed architectural extension; no claim that these mechanisms are implemented or validated.

## Executive recommendation

The Cognitive Substrate should evolve from a collection of specialist modules into an **object-centric, event-sourced, adaptive cognitive operating system**.

The most important refinements are:

1. Separate the model of **what the evidence supports** from the model of **what may happen**.
2. Use object-centric and relational state rather than one global recurrent hidden state as the only representation of the world.
3. Make memory management a learned but guarded policy, not just retrieval.
4. Make computation allocation an anytime, value-of-information decision over models, memory, solvers, simulators, and verifiers.
5. Require important plans and actions to carry evidence, preconditions, authority, and postcondition checks.
6. Evaluate whether experience improves future behaviour under interference and distribution shift.

The goal is not to replace every neural network with a symbolic system. The goal is to let heterogeneous mechanisms cooperate while preserving their distinct strengths and failure modes.

## 1. Two world models, not one

This is the first architectural change I would make explicit.

### 1.1 Epistemic world model — what is supported?

The epistemic model represents:
- observations and their source lineage;
- hypotheses and competing interpretations;
- belief confidence and calibration;
- temporal validity and source freshness;
- contradictions, supersession, retraction, and unresolved uncertainty;
- what is directly observed versus reported, inferred, or predicted.

Its authority derives from evidence and verification procedures. It does not get to declare an event real because a simulator or generative model produced it.

The existing `symthaea-communication` types are the starting foundation:
`SignalObservation`, `EventFrame`, `GroundedConceptGraph`, `MeaningHypothesis`,
`CommunicationResult<T>`, `Provenance`, and `CommunicationEvidence`.

### 1.2 Dynamical world model — what may happen?

The dynamical model represents:
- current estimated state and uncertainty;
- state-transition dynamics;
- causal dependencies and constraints;
- action-conditioned predictions;
- alternative futures;
- intervention and counterfactual results;
- model limitations and distribution-shift indicators.

It can be learned from data and improved from experience. Its output is a prediction or simulation, not an observation.

Symtropy can become an experimental backend for this model. Its forecasts should be scored against held-out outcomes and, where relevant, physical measurement. Agreement with the simulator is not independent evidence that the simulator is correct.

### 1.2.1 Bitemporal knowledge state

Every durable proposition should distinguish:
- **Valid time:** when the proposition applies in the world.
- **Transaction/knowledge time:** when Symthaea recorded, revised, or learned it.

This allows two different questions:
- "What was true on Tuesday?"
- "What did Symthaea believe on Tuesday, given only the evidence available then?"

The second question must not use evidence or lifecycle transitions recorded later. The current prototype adds explicit `valid_at` and `known_at` query times and replays lifecycle events only up to the knowledge-time cutoff, while still validating the complete log for integrity.

This is a major requirement for auditability, delayed reports, retrospective corrections, and measuring whether the system knew something before or after an event. A single timestamp on a memory chunk cannot answer these questions reliably.

### 1.3 The boundary between them

A predicted state may become a hypothesis in the epistemic model only with:
- its originating model and version;
- assumptions and conditioning data;
- a forecast horizon;
- uncertainty/calibration;
- later outcome observations and scoring.

A simulated event must remain marked as simulated. When the actual world is observed, the system compares prediction with observation and records the residual. It never silently rewrites the observation to match the prediction.

**Research hypothesis:** explicit separation of epistemic and dynamical state reduces simulation-to-fact leakage and improves calibration under model misspecification.

## 2. Object-centric, relational temporal dynamics

A single global hidden state is a useful compression mechanism, but it can become an information bottleneck. We should investigate a structured alternative:

- entities own local state and uncertainty;
- events update the entities they involve;
- relations couple local dynamics;
- the global workspace coordinates interactions and allocates attention;
- a compact global state is a derived summary, not the sole record.

Conceptually:

```
Entity A state ──┐
                 ├─ typed relation/event ── local state updates
Entity B state ──┘
          │
          ├─ temporal predictor (CfC/LTC/SSM)
          ├─ causal graph / constraints
          └─ workspace summary and task focus
```

Candidate implementation families:
- object-centric state-space models;
- graph neural dynamics;
- relational state-space models;
- per-entity CfC/LTC or Mamba-like temporal filters;
- sparse cross-entity attention for interactions;
- exact graph/event history as the source of reconstruction.

Do not immediately replace CfC/LTC or Mamba. Build a small synthetic environment where entity identity, interaction edges, and event order are known. Compare a single global latent baseline with per-entity state plus relational coupling.

Measure:
- identity persistence;
- state tracking by entity;
- event ordering;
- prediction error under changing topology;
- recovery after entity merges/splits or identity ambiguity;
- scaling in number of entities and active relations;
- compute and memory overhead.

A useful result would be a better quality/cost curve on multi-entity temporal tasks, not an architectural diagram with more boxes.

## 3. Memory as a policy-controlled lifecycle

The memory subsystem should have distinct responsibilities:

### 3.1 Evidence archive
Preserve original observations, source references, timestamps, media spans, and integrity metadata subject to retention and privacy rules. This is the recoverable evidence layer.

### 3.2 Episodic records
Store what happened in sequence: context, goals, observations, action proposals, attempts, verified outcomes, errors, and consequences.

### 3.3 Semantic belief views
Consolidate recurring patterns into hypotheses and concepts. Every summary and belief must retain links back to source episodes and evidence.

### 3.4 Procedural and policy memory
Store skills, tool recipes, failure avoidances, and task policies. A procedure should include preconditions, applicability, known failure modes, success criteria, and version history.

### 3.5 Learned neural memory
Use neural memory for learned salience, prediction, compression, and generalization only where controlled tests show improvement. It is a lossy view, never the sole evidence archive.

### 3.6 Memory-management controller
The outer loop decides:
- what to retain;
- what to index;
- what to consolidate;
- what to mark contested or stale;
- what to supersede or expire;
- what retrieval strategy to use;
- when an old procedure should be requalified.

The controller should optimize future task utility under storage, latency, privacy, and interference constraints. It should not maximize retrieval frequency or memory size.

A safe initial controller is deterministic and inspectable. Learned policies should run in shadow mode and be promoted only after held-out task and negative-transfer tests.

### 3.7 Separate decay, erase, and write

A further architectural distinction is emerging from fast-weight and delta-rule sequence models: **decaying old state, erasing a specific association, and writing new information are different operations**.

A scalar “memory strength” or one shared update gate cannot express all three decisions independently. A richer memory operator should expose:

- **Decay:** how quickly a trace loses influence as it becomes stale or irrelevant.
- **Erase:** which existing key-side associations should be selectively removed or revised to reduce interference.
- **Write:** which channels of new content should be committed, and with what strength.

Gated DeltaNet-2 is a useful recent example. It introduces separate channel-wise erase and write gates, alongside channel-wise decay. In the authors' matched 1.3B-parameter / 100B-token comparison, its recurrent average accuracy is 53.11 versus 52.39 for Mamba-3 MIMO; in the hybrid setting, 53.97 versus 52.72. On RULER multi-key NIAH, the recurrent score is 37.8 versus 18.0, and the hybrid score is 48.0 versus 46.6. Its ablations show that tying erase/write back together degrades the selected retrieval test, with the erase gate accounting for the larger share of that gain. These are author-reported benchmark results, not independent replications. [Paper](https://arxiv.org/abs/2605.22791), [official results and implementation](https://github.com/NVlabs/GatedDeltaNet-2).

Kimi Linear provides a complementary hybrid reference: Kimi Delta Attention plus periodic global Multi-Head Latent Attention. Its published model card reports a 48B-total / 3B-activated model, a 1M-token context, up to 75% KV-cache reduction and up to 6× decoding throughput in its evaluated setup; the published checkpoint is listed under MIT. This is a large-system reference, not a suitable direct local comparison against Symthaea's small-model experiments. [Paper](https://arxiv.org/abs/2510.26692), [model card](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct).

For a reproducible local model-family comparator, the official RWKV-7 1.5B checkpoint released in August 2026 is available in Transformers format under Apache-2.0. It is a base checkpoint, not a safety-aligned assistant; evaluate it on matched task fixtures and pin the exact tokenizer, checkpoint and inference revision. [Model card](https://huggingface.co/RWKV/RWKV7-1.5B-20260805).

**Symthaea design implication:** test independent decay/erase/write controls inside *derived neural or fast-weight memory*. Do not apply learned erasure to the authoritative evidence archive. Evidence is revised through explicit, auditable lifecycle events; neural caches and compressed representations may be selectively updated, invalidated, or rebuilt.

This yields a clean separation:

- evidence archive: immutable under normal operation, with explicit privacy erasure;
- belief/claim state: append-only supersession, contest, and retraction;
- learned fast-weight memory: adaptive decay, selective erase, and write;
- retrieval index/cache: disposable and rebuildable.

The Gated DeltaNet-2 reference implementation is released under NVIDIA's Source Code License-NC. Treat it as a research comparator only; do not add it as a Symthaea runtime dependency without a separate licensing review and an explicitly approved use path.

## 4. Anytime adaptive computation and active evidence acquisition

Current model routers primarily choose among models. Symthaea should choose among **computational actions**.

Candidate actions include:
- exact record lookup;
- lexical retrieval;
- HDC/ANN retrieval;
- graph traversal;
- ask a clarifying question;
- gather another observation;
- execute a symbolic rule or solver;
- run a sequence model;
- invoke a Transformer or multimodal specialist;
- simulate an intervention;
- ask an independent verifier;
- stop and abstain.

### 4.1 Sequential value of computation

For a current cognitive state (s), a candidate mechanism (a) has:
- expected reduction in decision-relevant uncertainty;
- expected improvement in task outcome;
- compute, energy, latency, and monetary cost;
- failure probability and failure severity;
- verification cost;
- reversibility and authority requirements.

Use a constrained value-of-computation policy:

```
Select action a only when:
  expected benefit(a | state) > measured cost(a)
  and hard safety / authority constraints hold
  and the remaining latency / compute budget permits it.
```

Do not compress safety into a reward term that the router can learn to trade away. Hard constraints remain external to the learned policy.

### 4.2 Anytime behaviour

The system should be able to return a supported partial result at any point, then continue computation only when expected value justifies it.

For example:
1. exact evidence lookup finds a supported answer;
2. stop without invoking a large model;
3. if evidence conflicts, retrieve contradictory sources;
4. if the proposition is compositional, use a graph or symbolic checker;
5. if the physical outcome is uncertain, simulate or request another observation;
6. if required assurance is still unavailable, abstain.

This creates a measurable route to better cost and latency than fixed deep reasoning on every request.

### 4.3 Router learning

Start with a rule-based reference router. Log candidate actions, propensities, predicted success, actual outcomes, and full costs. Later evaluate contextual-bandit or online policies on held-out task distributions.

Microsoft Switchcraft demonstrates that calibrated, cost-aware model routing and abstention can improve tool-call quality/cost on its evaluated workloads. UniScale studies joint optimization of routing and test-time scaling. Symthaea's opportunity is to route across a broader set of cognitive mechanisms and include evidence acquisition and verification.

## 5. Cognitive transactions: plans that carry their proof obligations

For consequential tasks, represent execution as a transaction with explicit stages:

```
Candidate plan
    ↓
Precondition and evidence checks
    ↓
Optional counterfactual / simulation
    ↓
Independent authorization
    ↓
Execution attempt
    ↓
Independent observation of result
    ↓
Postcondition verification
    ↓
Append experience and outcome
```

The transaction should retain:
- plan and goal identifiers;
- assumptions and source evidence;
- preconditions and constraints;
- expected outcomes and uncertainty;
- required authorizer and policy version;
- exact tool/actuator request;
- execution receipt;
- independent result observation;
- postcondition verifier and result.

This makes it possible to distinguish a proposal from an authorized action, an attempted operation from a completed operation, and a tool success response from an independently observed effect.

Mycelix can provide authority, identity, and provenance mechanisms. It must not be treated as the arbiter of factual truth. Symthaea's cognitive model cannot grant itself authority.

## 6. Multi-timescale state and updates

Use different update rates for different kinds of state:

| Timescale | State | Example |
|---|---|---|
| Sensor / milliseconds | modality-specific filters | video, audio, telemetry |
| Seconds / minutes | interaction and task state | current conversation, tool execution |
| Hours / days | episodes and active procedures | recurring work, project context |
| Weeks / months | semantic and procedural policy | stable patterns, qualified skills |
| Slow meta-loop | architecture and routing policies | memory-management policy, model selection |

Different components may update at different rates. A local SSM update should not automatically change global semantic memory. A learned memory policy should not modify model authority rules. A model-weight change should not bypass the qualification process.

## 7. New research hypotheses

| ID | Hypothesis | First falsifiable experiment |
|---|---|---|
| H8 | Separating epistemic and dynamical state reduces simulation-to-fact leakage | Inject deliberately wrong simulator forecasts and test belief/provenance contamination |
| H9 | Object-centric relational temporal state tracks multi-entity systems better than one global hidden state | Synthetic multi-entity tasks with identity swaps, topology changes, and held-out relations |
| H10 | Memory-policy learning improves future task success beyond retrieval-only memory | Paired stateful vs. reset trials with interference, drift, and transfer |
| H11 | Active evidence acquisition reduces unsupported conclusions at acceptable cost | Missing/contradictory evidence tasks with retrieval, observation, abstention actions |
| H12 | Anytime computation improves quality/cost compared with fixed-depth reasoning | Same task set, fixed model pool, compare always-deep vs. adaptive budget policies |
| H13 | Proof-carrying cognitive transactions reduce unauthorized or incorrectly reported actions | Fault-injected tool execution and postcondition tests |
| H14 | Separating decay, erase, and write reduces interference in learned fast-weight memory | Synthetic multi-key overwrite tasks with controlled distractors, reversals, and protected associations |
| H15 | Provenance-preserving evidence exchange outperforms consensus-memory merging under correlated sources and adversarial peers | Multi-agent partial-observation tasks with source overlap, stale peers, and privacy boundaries |

Each hypothesis requires a predeclared primary outcome, null result, negative controls, and held-out test cases.

## 8. Benchmark priorities created by these extensions

1. **Beyond Recall:** multimodal evidence retrieval, temporal localization, cross-modal relations, conflict detection, and memory updates.
2. **LongMemEval V2:** learned environment experience from agent trajectories.
3. **Memory-Centric Continual Learning protocol:** stateful-versus-reset performance, interference, adaptation, and transfer.
4. **Switchcraft / UniScale-inspired routing evaluation:** quality, cost, routing latency, and abstention.
5. **RULER multi-key NIAH and controlled fast-weight edit tests:** selective overwrite, interference protection, stale-key removal, and exact retrieval.
5. **Symtropy intervention suite:** closed-loop prediction and action outcomes, not just open-loop next-state accuracy.
6. **SWE-bench Pro V2 / Terminal-Bench 4.1:** complete agent capability under controlled tool and cost budgets.
7. **Sovereign Multi-Agent Memory:** local belief autonomy, correlated-source detection, evidence exchange, privacy and malicious-peer resilience.

The 2026 world-model benchmark survey is useful for taxonomy: every result should identify its capability target, open- or closed-loop protocol, metric family, and data source. This prevents an open-loop prediction score from being presented as evidence of competent interactive planning.

## 9. Implementation order

### Immediate and runner-independent
- add the evidence-linked memory record contract;
- construct deterministic fixtures for conflicting and time-scoped evidence;
- add simulator-to-fact contamination negatives;
- add multi-entity temporal synthetic scenarios;
- specify a common router trace schema and cost accounting;
- specify the cognitive transaction and postcondition receipt.

### Small local experiments
- compare global vs. object-centric state;
- compare fixed vs. anytime computation rules;
- evaluate memory write/read policies on synthetic history;
- compare shared-gate vs. separate decay/erase/write operators on multi-key state updates;
- test lifecycle replay and rollback logic.

### Heavy research only after measurable gains
- learned memory management;
- Titans/MIRAS-style neural memory;
- TTT or other online model adaptation;
- joint routing and test-time scaling;
- larger relational world models.

## 10. Sovereign distributed cognition

A multi-agent cognitive system should not be implemented as one global shared memory that every agent trusts.

Each agent should retain:
- its own observations and local evidence archive;
- its own belief state and unresolved hypotheses;
- its own knowledge-time history;
- its own privacy and disclosure policy;
- its own goals and tool authority;
- its own model versions and calibration history.

Agents can exchange typed, provenance-bearing objects:
- signed observation references or permitted evidence excerpts;
- claims with explicit support and contradiction links;
- qualified procedures with preconditions, test receipts, and known failure modes;
- predictions and intervention results with model/version and assumption metadata;
- benchmark and replication receipts.

### 10.1 Local belief, shared evidence

Receiving a claim from another agent should create a **reported hypothesis**, not overwrite local belief. The receiving agent should preserve the sender identity, source lineage, validity interval, and trust context; then decide whether to retrieve, replicate, test, contest, or abstain.

Agreement between multiple agents is not automatically independent corroboration. If all agents depend on the same source or model, their reports share a common cause. Provenance graphs must make correlated evidence visible.

### 10.2 Federated improvement without forced consensus

Federated learning or shared policy improvement may be explored, but each proposed update should carry:
- the training-data lineage and consent/privacy policy;
- client/site distribution and held-out evaluation;
- update provenance and integrity checks;
- contamination and backdoor tests;
- rollback criteria;
- the local agent's ability to accept or reject the update.

Do not average model parameters or merge memories merely because participants agree. Shared model updates and shared factual beliefs are different operations.

### 10.3 Mycelix boundary

Mycelix can supply identity, signatures, trust context, provenance, authorization and governance. It should not decide factual truth by vote or reputation. Symthaea's epistemic evaluator should assess evidence independently, while the action executor checks authority separately.

### 10.4 First benchmark: Sovereign Multi-Agent Memory

Construct a deterministic multi-agent environment with:
- distinct local observations and partial views;
- source overlap and correlated evidence;
- one deliberately stale or malicious peer;
- a private fact that may not be disclosed to another agent;
- a valid correction that reaches only some agents initially;
- a task requiring collaboration without collapsing the provenance chain.

Compare shared blackboard memory, majority-vote belief merging, evidence-reference exchange, and evidence-plus-qualified-procedure exchange.

Measure:
- evidence lineage preservation;
- detection of correlated-source pseudo-consensus;
- local belief-update correctness;
- privacy leakage and policy violations;
- time/cost to resolve contradictions;
- task utility under partial information;
- resilience to poisoned or stale peer updates.

**Design invariant:** a peer message can change what the agent investigates, but it cannot silently change what the agent treats as established fact or what it is authorized to do.

## 11. Decision rule

Symthaea's architecture should grow only when a component gives measurable, reproducible value.

Prefer the smallest system that:
- preserves evidence and provenance;
- improves held-out decisions;
- updates under new information;
- avoids negative transfer;
- respects authority boundaries;
- improves the quality/cost/latency frontier.

More components are not evidence of more intelligence. Better verified behaviour under controlled comparison is.
