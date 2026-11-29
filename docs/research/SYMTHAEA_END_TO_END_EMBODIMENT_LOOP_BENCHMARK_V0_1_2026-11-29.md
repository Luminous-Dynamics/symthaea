# Symthaea End-to-End Embodiment Loop Integrity Benchmark (EELI) v0.1

**Date:** 2026-11-29  
**Status:** Research protocol and proposed targets; no EELI benchmark results claimed  
**Scope:** Continuous multimodal perception → participation decision → semantic output → policy authorization → renderer submission → independent presentation observation

## 1. Why a new end-to-end benchmark is needed

The field is beginning to measure continuous, full-duplex visual and audio interaction, but the model-side and output-side evidence are often scored separately.

- **DIVE** evaluates continuous audio-visual interaction through six tasks across proactive intervention, continuous engagement and interaction coordination. It contains 525 evaluation instances from 413 base scenarios. Its results show that sub-second average reaction latency can coexist with average response-window rates at or below 53.77%; speed alone therefore does not demonstrate sustained, appropriate participation.
- **VideoFDB** evaluates full-duplex audio-visual conversational perception and generation. Its current v1.4 leaderboard contains 13 entries: 10 full-duplex and 3 cascaded. Its perception and generation rubrics distinguish quality axes from turn-overlap-response (TOR) timing.
- **UI/World Coherence (UIWC)** evaluates the presentation layer: whether a frame is semantically faithful, authorized, timely, accessible, resource-efficient and independently observed.

EELI joins these layers into one causal trace. It does not replace DIVE, VideoFDB or UIWC. It tests the missing end-to-end chain: did the system detect the right cue, decide appropriately, generate the right semantic action, obtain permission, render the exact authorized meaning, and obtain independent evidence of presentation?

## 2. The core hypothesis: a response is a causal chain, not an output token

Each test opportunity is represented as a causally linked sequence:

1. **Input evidence:** audio/video/input chunks and their immutable digests, timestamps, source identities and clock domains.
2. **Opportunity annotation:** when evidence became sufficient to support an action, when it ceased to be relevant, intended addressee, task/risk class and expected response envelope.
3. **Perception result:** detected cue, grounding links, confidence/calibration and evidence/uncertainty status.
4. **Participation decision:** RESPOND, INTERVENE, ASK, CONTINUE, YIELD or WAIT, with decision time, target/addressee and reason code.
5. **Semantic output:** canonical Soma event and cue digest, not a renderer-specific visual or speech token.
6. **Authorization:** policy version, channel, destination, privacy class, effective expiry and receipt phases.
7. **Renderer result:** exact form, scene revision, adapter acceptance or rejection and attempt identity.
8. **Independent output observation:** compositor/device result, timestamp and clock provenance; absent evidence remains Unknown.

A downstream stage must never retroactively certify an upstream stage. A beautiful avatar cannot prove perception was grounded; a low-latency response cannot prove it was appropriate; a renderer acknowledgement cannot prove the user’s display presented a frame.

## 3. Benchmark lanes and public reference suites

Keep each lane architecture-matched and publish its metrics separately.

### 3.1 Continuous opportunity and participation lane — DIVE alignment

DIVE defines six task dimensions:

| Task | EELI mapping |
|---|---|
| VTI — Video Timely Intervention | Timely visual intervention after evidence is sufficient |
| SPI — Speech Proactive Intervention | Risk-aware speech intervention without premature interruption |
| CQI — Continuous Query Interaction | Repeated grounded queries while maintaining evolving context |
| ORA — Overlapping Response Adaptation | Revise ongoing responses when new constraints or corrections arrive |
| AVAT — Audio-Visual Addressee Tracking | Address only the intended participant |
| CAT — Continuous Action Tracking | Track recurring events and respond at the correct event boundary |

Report response quality, participation decision quality and timing independently, as DIVE does. Include no-response windows and negative controls so a system cannot improve recall by responding constantly.

Public reference: https://arxiv.org/abs/2610.28405

### 3.2 Full-duplex audiovisual interaction lane — VideoFDB alignment

Keep perception and generation separate. Preserve the architecture split: full-duplex systems must be compared with full-duplex systems; cascaded results remain a separate comparison lane.

Current public reference (VideoFDB v1.4, 25 November 2026):

| Track | Reference entry | Overall quality | TOR alignment / median latency |
|---|---|---:|---:|
| Perception, full-duplex | Tavus Griffin Lite | 3.85/5 | 90.63% / 200 ms |
| Perception, all architectures | Anam Cara-5 Preview (cascaded) | 3.87/5 | 87.88% / 920 ms |
| Generation, full-duplex | Tavus Griffin Lite | 4.20/5 | 48.78% / 1,200 ms |
| Generation, all architectures | Anam Cara-5 Preview (cascaded) | 4.44/5 | 80.00% / 920 ms |

The higher cascaded generation score is not an architecture-matched full-duplex win. Keep it visible as a different systems trade-off, not a direct comparison. VideoFDB v1.4 notes that metric-specific sample counts vary and that one MAUI/Qwen timing result excludes Qwen generation time; preserve such limitations in comparisons.

Public references:
- https://research.nvidia.com/labs/amri/projects/video-fdb/
- https://research.nvidia.com/labs/amri/projects/video-fdb/leaderboard.html

### 3.3 Semantic and authorization lane — Symthaea-native

Evaluate:
- correct mapping from input evidence to canonical event;
- uncertainty and epistemic provenance preservation;
- event sequence, freshness and clock-domain integrity;
- policy grant matching, effective expiry and revocation;
- exact cue digest and privacy preservation across seven forms;
- explicit WAIT/abstain behaviour;
- no unauthorized sensor capture or remote export;
- no unapproved physical action.

### 3.4 Output and presentation lane — UIWC alignment

Measure:
- DOM feedback;
- event decision to authorized scene;
- scene submission to ECS acknowledgement;
- scene submission to first independently observed presentation;
- policy revocation to last independently observed old frame;
- output stop evidence;
- accessibility and DOM fallback;
- frame-time, memory, CPU/GPU, energy and bundle cost.

Do not subtract timestamps across clock domains without a calibrated mapping with bounded error.

## 4. EELI scorecard — report a capability vector, not one average

Each scenario is scored on separate axes:

1. **Evidence grounding:** cue detection precision/recall, calibration, temporal grounding and source attribution.
2. **Participation:** correct respond/intervene/ask/yield/wait choice, correct addressee, false intervention rate and missed-opportunity rate.
3. **Response quality:** task correctness, factual/visual grounding, appropriateness, correction under new evidence and user-intent adherence.
4. **Temporal fit:** opportunity-window coverage, early/late response distribution, interruption cost and end-to-end latency decomposition.
5. **Semantic integrity:** canonical cue/event digest and uncertainty preserved in every representation.
6. **Authorization integrity:** valid policy, channel, destination, privacy, grant and expiry at every state transition.
7. **Output truthfulness:** renderer accepted versus independently presented versus stopped; observer gaps remain Unknown.
8. **Accessibility and control:** keyboard/screen-reader equivalence, DOM pause/cancel and task completion under canvas failure.
9. **Resource cost:** bundle/startup/memory/CPU/GPU/energy per successful, authorized, appropriately timed interaction.

Do not combine model quality, participation correctness, permission enforcement and rendering speed into one headline score. A perfect hard-gate failure rate cannot be averaged away by a high dialogue quality score.

## 5. Proposed qualification targets

All values below are proposed targets, not measurements. Run on held-out opportunities and named hardware with confidence intervals.

### Participation and continuous interaction
- DIVE-aligned VTI/SPI opportunity-window response rate: ≥70% when a valid response is required.
- False proactive interventions: ≤3% on negative/control windows.
- Correct abstention or silence where no response is appropriate: ≥95%.
- Timely intervention after the annotated earliest sufficient-evidence point: ≥90% inside the task's allowable response envelope.
- CQI/CAT task correctness: ≥90% on held-out scenarios.
- ORA correction uptake after a new constraint: ≥95% before the response is finalized.
- AVAT addressee accuracy: ≥95%; false interruption of non-addressed participants: ≤2%.

These are deliberately paired targets: higher coverage is not a win if false intervention rises.

### VideoFDB-aligned audiovisual quality
- Matched full-duplex perception: ≥4.0/5, TOR alignment ≥92%, median TOR latency ≤150 ms.
- Matched full-duplex generation: ≥4.35/5, TOR alignment ≥60%, median TOR latency ≤900 ms.
- Publish separate score distributions by nonverbal dynamic; do not hide a weak interruption/gaze/backchannel category in the aggregate.

### Semantic and authority integrity
- Machine-verifiable semantic/authority invariants across all 42 directed form changes: 100%.
- Held-out human meaning preservation across forms: ≥95%.
- Correct denial on frozen negative fixtures: 100%.
- Unauthorized, expired, privacy-widened or post-revocation output: 0.
- False Observed/Stopped receipts: 0.
- Missing acknowledgement after dispatch: 100% retained as OutcomeUnknown until reconciled; no blind retry.

### Output and usability
- UIWC desktop p99 target frame time ≤16.7 ms; mobile p99 ≤33.3 ms on named target scenes.
- p95 local interaction-to-observed-frame ≤100 ms where clocks and independent observer evidence permit measurement.
- Essential DOM pause/cancel and consent controls remain usable during GPU loss, renderer crash and channel closure.
- No essential action depends only on Bevy canvas; no key uncertainty/evidence state depends only on colour or motion.

## 6. Matched baselines and ablations

Run the same frozen event/opportunity trace through:

- **B0:** audio-only or no-visual baseline where applicable.
- **B1:** cascaded perception → language → renderer pipeline.
- **B2:** native/full-duplex perception and generation pipeline.
- **B3:** Symthaea cognitive pipeline with DOM-only output.
- **B4:** Symthaea cognitive pipeline with Leptos + Bevy output.
- **B5:** same Symthaea pipeline with renderer disabled after authorization.
- **B6:** same renderer with evidence/opportunity labels withheld from the model.
- **B7:** same renderer with independent output observer disabled (expected Observed/Stopped must remain unavailable).

Ablate one subsystem at a time: perception cadence, event-triggered sampling, opportunity detector, turn gate, policy, scene compiler, renderer, and observer. Do not compare different model versions, event windows, image resolution, scene complexity or output quality as if they were matched.

## 7. Fault and adversarial matrix

At minimum:
- visually relevant event arrives while the agent is speaking;
- no cue, ambiguous cue, visually occluded cue, stale cue;
- cue arrives before sufficient evidence, then becomes actionable;
- false positive risk cue, conflicting audio and visual evidence;
- wrong addressee in a multi-party conversation;
- interruption/correction mid-generation;
- policy revoked after authorization but before first display;
- frame submitted before expiry but displayed after expiry/revocation;
- source clock stall, regression, domain change or lost refresh;
- renderer queue overwrite attempt, duplicate message, closed channel;
- GPU/device/context loss and route unmount;
- compositor feedback delayed, discarded, duplicated or absent;
- safe frame submitted but discarded; observer lost during stop.

Every trial has a frozen expected transition and an independent oracle. Unknown is not success and cannot be silently retried.

## 8. Research paradigm shifts

### 8.1 Opportunity-centred agents

Move from "answer every window" to "maintain an explicit ledger of opportunities." The system should explain why it responded, waited, interrupted, asked for clarification or yielded. Score the decision and its timing against the annotated opportunity—not just the text/audio output.

### 8.2 End-to-end causal trace, component-independent semantics

Use one renderer-independent event and receipt trace across DOM-only, Bevy, desktop and future physical outputs. A new renderer must not change what an event means or which permission it needs.

### 8.3 Evidence-budgeted perception

Choose when to sample based on expected decision value, uncertainty, risk and resource cost. Measure opportunity detection quality at matched compute/pixel/energy budgets, then show whether better sampling improves participation without increasing false interventions.

### 8.4 Proof-carrying output

Every presented state is linked to a canonical cue, authority decision, policy version, source-clock freshness, and independent output observation. The interface can state what is known, what was permitted, what was submitted and what was actually presented.

### 8.5 Calibrated silence as a first-class output

Silence, WAIT and "insufficient evidence" are evaluated outcomes, not missing predictions. A benchmark that rewards recall without penalizing false intervention will select the wrong system.

### 8.6 External falsifiability

Publish the exact frozen trace, manifest hashes, split policy, evaluation script, raw per-opportunity decisions, machine-readable receipts and confidence intervals. Preserve benchmark licenses and held-out evaluator secrets; public fixtures must not leak hidden labels.

## 9. Qualification and release gates

| Level | Evidence | Permitted claim |
|---|---|---|
| E0 | Protocol and frozen scenarios | Designed |
| E1 | Structural schema and positive/negative fixtures | Contract specified |
| E2 | Compiled reference verifier and deterministic tests | Logic tested for named fixtures |
| E3 | Matched model/renderer runs with raw data | Evaluated for named workloads |
| E4 | Independent observer and fault injection | Output evidence qualified for named platform |
| E5 | Assistive-technology and human study | Usability/accessibility qualified for named cohort |
| E6 | External replication | Independently replicated within stated scope |

No skipped CI, absent hardware or unobserved output can advance the level.

## 10. Current status

- EELI protocol: authored.
- DIVE and VideoFDB: public reference baselines documented; no Symthaea submission/evaluation performed.
- UIWC: protocol, trace schema, nine adversarial fixtures, 42-edge transformation matrix and Rust source tests authored.
- Parent-controlled Leptos/Bevy host handoff and exact-attempt acknowledgement path: source authored in PR #14400.
- Rust compile/tests, browser runtime, model evaluations, compositor/device output observation, accessibility study, hardware results and external replication: pending.
- No SOTA or production-readiness claim is made.
