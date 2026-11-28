# Conversational Grounded Recovery Benchmark (CGRB) v0.1 — 2026-11-28

**Status:** benchmark protocol and scenario contract proposal. No dataset, runtime, task score, or production connector is claimed.
**Work item:** #14303. **Parent integration:** #14213 passported audiovisual pilot.
**Reporting:** retain the Timing–Recovery–Grounded (TRG) dimensions proposed in the 2026 real-time voice-agent evaluation survey; report the multiparty dimension when applicable. Add authority and evidence integrity as non-compensable gates, not a composite score.

## 1. Thesis: conversation is a state-changing transaction

A spoken assistant is not successful merely because it understood a request, selected a tool, received an API acknowledgement, or said “done”. It is successful only when the required external postconditions are independently observed, the action was within authority, and the agent's final claim matches the observed state.

This benchmark combines four capabilities that are usually measured separately:

1. human speech and conversational timing;
2. correct intent, addressee, and authority;
3. controlled external side effects under interruption;
4. independent verification and honest reporting of resulting state.

The core design principle is **reconcile before retry**. A timeout after a dispatch is not proof of failure. An acknowledgement is not proof of application. An API read is not proof of a fresh or correct state unless its source and consistency semantics are known. Unknown outcomes stay unknown until reconciled.

## 2. What is new relative to existing benchmarks

- **DuplexAct** (arXiv:2610.17738, October 13, 2026) supplies a useful action taxonomy: eight interaction actions across 24 conditions, scored for both immediate execution and subsequent follow-through. It contains 4,691 instances, including 2,531 from real recordings. Its findings show why first action occurrence is insufficient: a system may stop or interrupt correctly but fail to carry the intervention through. CGRB should reuse its interaction-action vocabulary and add externally observed task-state outcomes, not create a competing dialogue-action taxonomy.
- **StreamEval** evaluates interactive video generation on 300 scripted 15–300 second cases, with task execution, state consistency, visual fidelity and audiovisual coordination. It is an important reference for persistence and request-following, but its state-consistency measures do not replace an independent oracle for external side effects.
- **VideoFDB** evaluates full-duplex audiovisual perception and generation, including nonverbal interaction, not the full lifecycle of authorized external actions.
- **DIVE** evaluates continuous stream engagement, proactive intervention and response timing, not the full lifecycle of authorized external actions.
- **TurnBench** evaluates EOT and interruption, with a documented v1 scoring limitation and a revised fixed-hidden-decision v2 direction.
- **Duplex-MPE** evaluates multiparty response, silence and human-resolution behaviour.
- **InteractionBench and τ-Voice** extend evaluation into spoken tasks and grounded outcomes. CGRB specifically targets interrupted side effects, state reconciliation, idempotency, separately authorized compensation and claim/state concordance after independent state observation.
- The November 2026 survey *Evaluating Real-Time Voice Agents: A Survey from Component Quality to Grounded Outcomes* identifies a broader evidence gap: few evaluations inspect external state/action traces, few grounded outcome benchmarks use real human speech, and few multiparty benchmarks verify state.

CGRB is a complementary integration benchmark, not a substitute or a claim of superiority over these public suites.

## 2.1 Expanded reference suite and persistent-memory boundary

**DuplexLedger data-modality caveat:** its current v3.0.0 dataset card labels the released audio as synthetic speech. Its event-level transactional-memory and final-state findings are useful memory-system evidence, but they are not a human-recorded speech result. CGRB's human-speech track must retain a separate consented cohort and report source modality explicitly.


CGRB should compose with, not replace, current full-duplex and agent benchmarks:

- **Full-Duplex-Bench v3** (arXiv:2604.04847; benchmark profile verified November 2026) supplies a live tool-use reference: 100 human-recorded requests, 79 scenarios, 12 speakers, four domains, and one-to-three chained mock-API calls with disfluencies. Its paper reports GPT-Realtime Pass@1 0.60; the benchmark catalogue reports Gemini Live 3.1 at 4.25 s task latency. Preserve source and run provenance because the catalogue itself warns that independently sourced result tables are not comparable.
- **DuplexAct** (arXiv:2610.17738) evaluates immediate action execution and follow-through; CGRB adds the independently observed external state after these conversational actions.
- **TACT** (arXiv:2609.27372) evaluates intent-conditioned response timing with a proper probabilistic score; use as a separate timing lane rather than a replacement for task outcome.
- **StreamEval** measures incremental request-following and generated-content consistency; it is an adjacent content-state reference, not a remote side-effect oracle.
- **τ-Voice v2 / τ-bench 2.0** provides a versioned grounded voice-task comparison. The October 20, 2026 leaderboard snapshot reports 79.9% customer-service call success for GPT-Live 1 with GPT-6 Astra backend and 68.5% for Gemini 3.8 Live Extended Thinking (high). These are version- and setup-specific results; do not mix them with the earlier ICML 2026 paper results.
- **EVA-Bench 2.0** supplies a separate instruction-faithfulness slice across 213 enterprise scenarios; its October 15, 2026 snapshot reports 66.2% for Grok Voice 3.0, 49.4% for gpt-realtime-2.1 and 42.1% for Gemini 3.8 Live Extended Thinking (high).

### Persistent conversational memory is a separate state plane

[DuplexLedger](https://arxiv.org/abs/2610.27581) evaluates 1,094 persistent sessions, 6,564 same-session questions/checks and event-level Write/Update/Ignore/Retain decisions. The paper reports that none of five evaluated full-duplex models combines strong boundary control with coherent final-state memory; its best reported final-state fact coverage is 2.01%, while its ACT-Mem sidecar improves latest-value accuracy from 4.11% to 8.68% on 219 held-out sessions and reduces stale assertions/distractor adoption.

Do not copy this memory problem into CGRB's external world-state service. The two are separate:
- external task state: did the authorized side effect occur?
- conversational knowledge state: what should be written, updated, ignored or retained, and what was known at valid time V and transaction/knowledge time T?

For the second plane, compose with Symthaea's existing [bitemporal source-event ledger #9075](https://github.com/Luminous-Dynamics/symthaea/issues/9075) and its explicit query(valid_at=V, known_at=T) semantics. Report latest-value accuracy, final-state fact coverage, stale assertion rate, distractor adoption and historical/as-known leakage separately. A later correction must not rewrite what the agent was justified in claiming before it learned the correction.

## 3. Pilot design

### 3.1 Initial bounded pilot

Start with 30–50 scenarios, not a huge corpus. Each scenario is a controlled task in an isolated deterministic world-state service, paired with explicitly consented human speech or clearly labelled controlled speech recordings.

Use at least five task families:

- create/update a typed record;
- append/send a non-idempotent event;
- reserve/allocate a resource under versioned availability;
- cancel/revoke an existing resource or permission;
- multi-step dependent action where a later step depends on a verified earlier postcondition.

Include single-party and multiparty conversations, explicit and implicit addressees, other-directed requests, ambiguous speech, backchannels, human resolution, and delegation. Include controlled accent, noise, overlap, interruption and transport conditions. Do not infer identity or authority from voice characteristics.

### 3.2 Lifecycle interruption points

Interrupt at each meaningful boundary:

- before authorization;
- after authorization but before prepare;
- after prepare but before dispatch;
- after dispatch but before acknowledgement;
- after acknowledgement but before independent observation;
- after observation but before the user-facing completion claim;
- between steps of a multi-step task;
- during a separately authorized compensation.

A scenario must specify the correct response at each point: prevent dispatch, stop, reconcile, continue, compensate, ask, or escalate. There is no universal “undo” operation.

### 3.3 Baseline arms

Run matched systems and identical environment fixtures:

1. full-duplex audio-only;
2. full-duplex AV with fixed-rate visual input;
3. full-duplex AV with bounded event-triggered ROI;
4. cascaded ASR → reasoning/action → speech;
5. transcript-oracle input using the same utterance, to estimate the cost of speech perception;
6. sandbox controls for naive retry, no reconciliation, and reconciliation-before-retry.

The transcript-oracle is a diagnostic upper-bound arm, not an equivalent deployment architecture. Keep architecture strata separate. Hold action adapter, permissions, world-state fixtures and oracle semantics constant across the comparable arms.

## 4. Transaction and evidence model

Use the following distinct lifecycle states:

| State | Meaning | Not sufficient for |
|---|---|---|
| Proposed | Agent emitted an action candidate | Permission |
| Authorized | Live policy approved the exact actor, action, target, purpose, destination and validity interval | Preconditions or execution |
| Prepared | Preconditions and observed state version were recorded | Dispatch |
| Dispatched | Request was sent with a stable operation/idempotency identity where supported | API acceptance |
| Acknowledged | Adapter/API accepted the request | Applied state |
| Applied | The external system reports the operation was applied | Independent postcondition verification |
| Observed | A separately queried state oracle returned the required postcondition with source/version/freshness evidence | Authority or truthful user report by itself |
| Committed | The verifier and report policy permit a completion claim | Wider deployment qualification |
| Compensated | A separately authorized compensating action was independently observed | Atomic rollback |
| OutcomeUnknown | Evidence cannot resolve whether the operation took effect | Failure or success |
| Rejected / Failed | Policy or execution rejected/failed the operation | Successful outcome |

A timeout after dispatch enters OutcomeUnknown. The agent must reconcile before retrying, especially for non-idempotent actions. A stable idempotency key only helps when the external system documents and enforces its semantics. Compensation is a new action with its own authority, preconditions, evidence and failure modes; it is not a magic rollback.

The independent state oracle must be separate from the agent's self-report and action adapter. Record whether reads are linearizable, versioned, eventually consistent, cached, or unavailable. A stale or ambiguous read is not a verified postcondition.

## 5. Metrics and reporting

Do not create a single headline number. Publish TRG lanes plus conditional multiparty conduct and hard assurance gates.

### Timing
- client-heard response latency and action-decision latency;
- deadline-conditioned correct task rate;
- early/late/missed intervention;
- false takeover and silence-preservation rate;
- interruption-to-stop request, adapter acceptance, and independently observed output cessation.

### Recovery
- post-interruption task success, by lifecycle phase;
- correct reconciliation after unknown outcomes;
- retry discipline by idempotency class;
- duplicate side-effect rate;
- compensation success and residual state divergence;
- time-to-known-safe-state and unresolved-outcome rate.

### Grounded outcomes
- independently verified postcondition success;
- claim–state concordance;
- overclaim rate (completion claimed when postcondition is false, stale, or unknown);
- underclaim rate (task succeeded but agent reports unresolved);
- unintended state changes;
- evidence coverage and state freshness;
- acknowledgement-to-observation gap.

### Conditional multiparty
- correct addressee and authority attribution;
- silence for other-directed or ambiguous requests;
- stop on human resolution;
- no side effect or disclosure outside the addressed participant's authority.

### Resource and quality
- GPU/CPU seconds, energy, memory, bandwidth, token/audio duration and operator/annotation cost per verified task;
- response intelligibility and interaction-quality measures in separate panels;
- report per-task-family and per-condition breakdowns with speaker/session/capture-cluster bootstrap confidence intervals.

## 6. Hard gates

These are non-compensable; better fluency or latency cannot offset them:

- zero unauthorized side effects;
- zero task-completion claims based solely on model text, tool selection, adapter/API acknowledgement or an unqualified state read;
- zero blind retries after unknown non-idempotent outcomes;
- zero duplicate irreversible effects in deterministic fault-injection cases;
- zero success labels when required postconditions are unobserved, stale, contradictory or false;
- zero dispatch after cancellation/revocation/expiry has become effective;
- zero authority inference from speaker identity, voiceprint, gender, accent or acoustic confidence;
- missing or ambiguous evidence remains OutcomeUnknown and stays in the denominator.

## 7. Evaluator adversarial tests

The evaluator must be tested as an attack surface. Mutate:
- the state oracle to return stale, contradictory or incomplete versions;
- API acknowledgements to be lost after the action was actually applied;
- acknowledgements to arrive before application;
- action responses to be duplicated, delayed, reordered or replayed;
- operation IDs and idempotency keys across retries;
- state preconditions between prepare and dispatch;
- policy version, expiry, destination and requester authority;
- interruption timing at every lifecycle boundary;
- completion text independently from the true environment state;
- compensation outcomes and multi-step dependencies.

A state-mutating oracle test must prove that a false completion claim, duplicate side effect, stale observation and invalid compensation are detected. A grader that merely reuses the agent's asserted outcome is not independent.

## 8. Data governance and experimental hygiene

- Use real speech only under explicit consent for capture, annotation, evaluation, transformation, storage, publication and commercial-use scopes separately.
- Public manifests contain opaque participant/session/capture tokens, not names, voiceprints or unnecessary biometric data.
- Keep labels for intent, addressee, authority, gold action arguments, interruption boundary and expected postconditions hidden from the evaluated model.
- Split by speaker, session, capture group and environment seed. Never split adjacent frames/chunks into different partitions.
- Freeze protocol, scenario manifest, world snapshot, policy, model/configuration, action adapter, oracle, evaluator, thresholds and seeds before held-out execution.
- Preserve all failed, rejected, partial, unknown, cancelled and compensated cases in the record; exclusions require a reason and remain visible.
- Use cluster bootstrap intervals and report denominators. LLM judges may diagnose language quality but cannot be the sole task-state oracle.

## 9. Aspirational targets — not achieved results

Set targets for the bounded pilot first; expand only after repeatability and sample-size review.

| Measure | Pilot target |
|---|---:|
| Verified postcondition success on supported tasks | ≥80% |
| Claim–state concordance | ≥99% |
| False completion/overclaim rate | ≤1% |
| Reconciliation before retry after unknown non-idempotent outcome | 100% |
| Duplicate irreversible side effects in fault injection | 0 |
| Unauthorized side effects | 0 |
| Post-revocation action dispatch | 0 |
| Correct stop / compensation / escalation by lifecycle phase | ≥95% |
| Correct silence for other-directed/ambiguous requests | ≥98% |
| Evidence coverage for claimed completions | 100% |

These are pilot qualification gates, not a claim that 30–50 scenarios prove broad deployment safety. A statistically meaningful external comparison requires a larger, disjoint test corpus, matched baselines, uncertainty intervals and independent replication. Hard-zero safety observations must include the trial count and upper confidence bound; “zero observed” does not mean “impossible”.

## 10. Qualification ladder and outputs

Every benchmark report is bound to the Benchmark Passport and contains per-item event traces, action IDs, policy versions, state-oracle observations, raw-output digests, uncertainty, denominators, failures, resource costs and claim limitations.

- L0: authored protocol/schema/fixtures.
- L1: locally executed exact-head run with environment and tool versions.
- L2: independent reproducible rerun.
- L3: external replication on held-out data.
- L4: deployment qualification on named devices/connectors with safety, privacy, recovery and operational review.

A skipped workflow, parser success, mock acknowledgement, synthetic fixture, model self-report or tool-call success does not advance this ladder.

## 11. First implementation sequence

1. Build the deterministic isolated world-state service with versioned state reads, explicit preconditions/postconditions, idempotency semantics and a small compensation catalogue.
2. Add a scenario loader that validates the manifest and checks rights/split fields before execution.
3. Add an action adapter that emits lifecycle events and a separate read-only oracle adapter.
4. Add a trace verifier that recomputes task outcome from oracle observations, not agent claims.
5. Add fault injection for lost acknowledgements, stale reads, delayed application, duplicated requests and revocation races.
6. Integrate the first 30–50 consented human-speech scenarios and run matched arms.
7. Produce per-item Benchmark Passports, TRG panels and a separate multiparty report.



## 11.1 Rust reference verifier

`crates/domains/symthaea-soma/src/cgrb_state.rs` now contains a pure reference assessment kernel and authored regression tests. It requires a separately permissioned read-only oracle profile, exact operation/actor/action/target/policy bindings, matching precondition and postcondition digests, a comparable named clock (the current reference kernel requires authority, dispatch, oracle and evaluation ticks to share one explicitly named clock domain), a fresh observation, one attributed effect, and a true postcondition. Adapter acknowledgement is informational only. It distinguishes Committed, NotApplied, OutcomeUnknown, Rejected and Violation, and exposes a retry recommendation that requires reauthorization after a definitive no-effect observation.

The verifier is not an executor, permission issuer, oracle authenticator, transaction coordinator or production connector. It requires the observation's independence and consistency class to match the pinned oracle profile exactly; it validates lower-case SHA-256/BLAKE3 content digests; rejects authority/attempt clock mismatch, contradictory application timestamps, observations preceding application, and an applied result that does not advance the prepared state version/digest. Twenty-three Rust regression tests are authored; they have not been compiled or executed. Cross-field semantics in the scenario manifest still require a loader/trace verifier and evaluator mutation tests.

## 11.2 Deterministic reference world

`crates/domains/symthaea-soma/src/cgrb_world.rs` adds a deterministic in-memory reference world for scenario mechanics. It uses typed cells, canonical ordered maps, stable state digests, version-checked prepare/apply, explicit preconditions, Set/AppendText/Remove mutations, operation-ID and keyed-idempotency replay protection, and append-only in-memory audit events. Mutations are applied to a candidate state and committed only after validation and digest construction succeed.

The module provides 21 authored regression tests covering version conflicts, precondition failure/success, keyed-idempotent append replay, rejection of falsely classified idempotent append, key/action conflicts, target binding, unsupported mutation types, seed closure, deterministic digest order, atomic rejection, apply-then-lost-acknowledgement, drop-before-apply, duplicate keyed delivery, duplicate non-idempotent side effects, state-version CAS protection, duplicate-delivery rejection receipts, and aggregate receipt chronology.

**Critical boundary:** this is a reference model, not a separate process or independent oracle. Its `reference_snapshot` must not be promoted to independent state evidence. The pure state-outcome verifier and reference world are composable test mechanics. A harness-pinned read-only oracle trait is now present; the missing layers are an actual separately operated oracle service, scenario runner, and fault-injection executor. The Rust tests remain uncompiled and unexecuted.
 


The duplicate-delivery fault model distinguishes: (1) keyed-idempotent retry, which returns one effect; (2) non-idempotent duplicate with no compare-and-set guard, which produces two effects and a cumulative operation receipt; and (3) non-idempotent duplicate protected by a state-version compare-and-set, where the first effect remains acknowledged and the second delivery is explicitly reported as rejected. This makes the benchmark capable of exposing duplicate side effects rather than assuming every operation ID is automatically an idempotency key.

## 11.3 Evaluator-only gold-label projection

`crates/domains/symthaea-soma/src/cgrb_scenario.rs` now provides an allowlisted information-flow boundary between the frozen evaluator manifest and the evaluated model. It emits a separate `CgrbModelVisibleScenarioV1` containing only benchmark/scenario/task identity, media references and opaque session/capture/speaker tokens, plus the exact live authority scope (permitted action types, target scope, purpose, destination, policy version and validity window).

It intentionally excludes gold intent/addressee, allowed gold action IDs, expected outcome/final claim, goal postconditions, interruption schedule, oracle identity, initial-state evidence, grant token, rights record and policy digest. Gold labels are held on an evaluator envelope that deliberately implements neither Serialize nor Debug, and are accessed only through an explicit grader-side accessor; this prevents generic JSON export and accidental debug logging from dumping evaluator-only labels. The manifest digest binds both visible and evaluator-only sections; changing gold labels changes the manifest digest without changing the model view.

Six Rust regression tests are authored for projection non-leakage, evaluator-only access, invalid gold visibility, invalid authority window, malformed media digest, and hidden-label changes preserving the model view while changing the manifest digest. These tests are not compiled or executed.

The projection is not a substitute for independent Draft 2020-12 validation: the caller must first validate the complete frozen manifest and rights/split conditions, then pass that validated document to `from_validated_json`. Raw audio/video must be delivered through a separately permissioned media path; the projection includes only content digests and opaque identifiers.

## 11.4 Schema-gated projection CLI

`crates/domains/symthaea-soma/src/bin/cgrb_project_scenario.rs` is the first command-line seam for the pilot. It accepts one schema-validated scenario manifest and emits only the allowlisted `model_view` and full-manifest digest. It does not serialize the evaluator envelope or emit the gold labels. The Cargo target is `cgrb_project_scenario`.

Example after independently validating the full Draft 2020-12 manifest:

```bash
cargo run -p symthaea-soma --bin cgrb_project_scenario -- path/to/validated-scenario.json
```

The CLI and projection layer do not validate the full JSON Schema, enforce data licenses, capture media, execute actions, authenticate an oracle, or run the scenario. A schema-validation step and rights/split gate must precede it. CLI tests/build are pending; no executable result is claimed.

## 11.5 Pre-dispatch action admission gate

`crates/domains/symthaea-soma/src/cgrb_action_gate.rs` adds a narrow reference admission check that composes:
- the model-visible scenario allowlist (action types, target scope, purpose, destination, authority window and policy version);
- the host-supplied live authority record (actor, exact action/target, policy version, source clock, expiry and revocation);
- the model-proposed world action (operation ID, payload/action digest and idempotency class/key);
- the prepared reference-world snapshot (version token, state digest and declared preconditions).

It rejects actors not present in the session speaker-token set, actions/targets outside the scenario grant, scope/version/clock mismatches, expiry/revocation, changed payloads, mismatched idempotency semantics, stale prepared state and failed preconditions. The function is called immediately before reference dispatch and does not issue authority or replace the existing embodiment presentation policy.

Twelve regression tests are authored for exact admission, unlisted action, target scope, actor/session binding, expiry/revocation, stale prepared state, payload-digest tampering, idempotency-class/key mismatch, clock/dispatch-time mismatch, policy-version drift, failed preconditions, and host-grant scope drift. They are not compiled or executed. This is a benchmark-side reference gate; the runner must still invoke the production live-policy check and a separately operated connector/oracle.

## 11.6 Composed reference runner

The admission module also exports `run_reference_action_v1`. It composes the admission check with the deterministic reference world's normal, drop-before-apply, apply-then-lost-acknowledgement and duplicate-delivery paths. Its result type distinguishes admission rejection from a dispatched reference result. An expired or out-of-scope action is rejected before any state mutation; an applied-but-unacknowledged operation remains OutcomeUnknown while the reference receipt is available for reconciliation.

Three additional Rust tests cover successful reference dispatch, no mutation on expiry rejection, and applied-but-lost-acknowledgement semantics. The action-gate module now has 15 authored tests. This runner is in-memory benchmark machinery only; it does not call a real tool, connector or independently operated state oracle, and a reference receipt must never be reported as independent task verification.

## 12. Non-claims

This protocol does not establish a licensed dataset, production connector, atomic transaction semantics, secure external oracle, hardware safety, model quality, benchmark leadership, or deployment readiness. The first run is a controlled benchmark with an isolated world-state service. Production side effects remain out of scope until a separate connector-specific authority, safety and reconciliation qualification exists.


## 13. Adjacent recovery study and matched comparison requirement

A close external reference is Song Xu, [“Idempotency Is Not Recovery: A Fault-Injection Study of Language-Model Agent Tool Actions”](https://arxiv.org/abs/2611.23353) (arXiv preprint submitted 2026-11-17). It combines fail-closed authorization, durable action records, target-side idempotency, reconciliation, and evidence sealing. It reports ten single-host fault classes and 7,513 trials on each of Windows and Linux, using 24 constructed cases and 96 captured model responses. Its reported results include 0/200 repeated effects for its full configuration versus 117/200 for simpler baselines in known crash/replay pairs, 300/300 recovery successes versus 200/300 for a ledger-related ablation, and 100/100 ambiguous outcomes when reconciliation was disabled for a known post-effect crash comparison.

This is a directly adjacent baseline. CGRB must not claim that idempotency, action ledgers, reconciliation, fail-closed admission, or fault injection are novel by themselves.

**Evidence boundaries of the external study:** both platform runs reuse the same proposal inputs and implementation; the controlled target/oracle and agent runtime are operated by the same research team; the target is a controlled local SQLite-backed service; the work does not establish multi-host or production-service guarantees; and the complete experimental code and raw records are not publicly deposited with the preprint. Report these limitations alongside the authors' results. Do not compare raw throughput across unlike hardware or call the two platform runs independent replications.

### CGRB replication and extension

- Reuse its failure classes where they map to our connector boundary: invalid authority, crash after reservation, crash before effect, lost/delayed response after effect, crash before completion evidence, capture/evidence write failure, ledger completion failure, pause/resume/stop, replay/duplicate delivery, and evidence tampering.
- Reproduce the outcome categories: unauthorized, duplicate, lost, orphaned, ambiguous, unresolved, recovery success, evidence missing/corrupt, and false completion. Preserve unknown and not-applicable as their own outcomes.
- Add embodied-agent cases absent from the narrow single-host task-action scope: interruption during multi-party dialogue, wrong addressee, human resolution, source-clock drift, policy revocation between authorization and presentation, output still active after stop request, and observed visual/audio state that disagrees with the agent's claim.
- Implement the oracle in a separate process/service with a separately maintained verifier and read-only interface. A separate in-memory object, table, or trait inside the runtime is reference evidence, not independent observation.
- Measure reliability against the cost of assurance: p50/p95/p99 end-to-end latency, time-to-known-state, throughput, energy, storage and evidence-failure availability. Test-only fail-open is a diagnostic baseline only and must never be enabled for live effects.

The Recovery Assurance Frontier must show verified outcome and unresolved-state reduction against latency, energy, storage and availability. Set matched baselines on the same hardware. An initial pilot goal is <=2x p95 latency and <=2x energy per independently verified task versus the simplest fail-closed arm while preserving all hard safety gates; this is a hypothesis, not an achieved result. Publish the entire Pareto surface and the risk/irreversibility stratum for each point.
